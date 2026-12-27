// Copyright Allo authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

#include "test_utils.h"

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
  using Microseconds = std::chrono::duration<double, std::micro>;
  return Microseconds(Clock::now() - start).count();
}

std::vector<char> load(const std::string &path, size_t size) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (file.tellg() != std::streamoff(size))
    throw std::runtime_error("Incorrect BF16 input size: " + path);
  std::vector<char> bytes(size);
  if (!file.seekg(0).read(bytes.data(), bytes.size()))
    throw std::runtime_error("Failed to read " + path);
  return bytes;
}

struct Stage {
  xrt::kernel kernel;
  xrt::bo bo_instr, bo_in0, bo_out1, bo_in2;
  char *bufIn0, *bufOut1, *bufIn2 = nullptr;
  size_t instr_count;

  void prepare_buffers(xrt::device &device,
                       const std::vector<uint32_t> &instr_v, size_t input_bytes,
                       size_t output_bytes, size_t second_input_bytes) {
    instr_count = instr_v.size();
    bo_instr = xrt::bo(device, instr_count * sizeof(uint32_t),
                       XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    std::memcpy(bo_instr.map<void *>(), instr_v.data(),
                instr_count * sizeof(uint32_t));
    bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    bo_in0 = xrt::bo(device, input_bytes, XRT_BO_FLAGS_HOST_ONLY,
                     kernel.group_id(3));
    bo_out1 = xrt::bo(device, output_bytes, XRT_BO_FLAGS_HOST_ONLY,
                      kernel.group_id(4));
    bufIn0 = bo_in0.map<char *>();
    bufOut1 = bo_out1.map<char *>();
    if (second_input_bytes) {
      bo_in2 = xrt::bo(device, second_input_bytes, XRT_BO_FLAGS_HOST_ONLY,
                       kernel.group_id(5));
      bufIn2 = bo_in2.map<char *>();
    }
  }

  double launch() {
    unsigned int opcode = 3;
    auto start = Clock::now();
    auto run =
        bo_in2 ? kernel(opcode, bo_instr, instr_count, bo_in0, bo_out1, bo_in2)
               : kernel(opcode, bo_instr, instr_count, bo_in0, bo_out1);
    auto status = run.wait();
    double us = elapsed(start);
    if (status != ERT_CMD_STATE_COMPLETED)
      throw std::runtime_error("Kernel did not complete");
    return us;
  }
};

int main(int argc, char **argv) {
  const bool verify = argc > 1 && std::string(argv[1]) == "--verify";
  int arg = verify ? 2 : 1;
  if (argc - arg != 2 && argc - arg != 5)
    throw std::runtime_error("Expected [--verify] N and one or four projects");
  const size_t n = std::stoul(argv[arg++]);
  const size_t head_bytes = n * 64 * 2, matrix_bytes = n * n * 2;
  auto q = load("Q.data", head_bytes);
  auto k = load("K.data", head_bytes);
  auto v = load("V.data", head_bytes);

  // The four unfused kernels share one context and have separate buffers.
  const bool fused = argc - arg == 1;
  xrt::device device(0);
  xrt::xclbin xclbin(fused ? std::string(argv[arg]) + "/build/final.xclbin"
                           : "shared.xclbin");
  device.register_xclbin(xclbin);
  xrt::hw_context context(device, xclbin.get_uuid());
  std::vector<Stage> stages(argc - arg);
  for (size_t j = 0; j < stages.size(); ++j) {
    auto &stage = stages[j];
    const bool first = j == 0, last = j + 1 == stages.size();
    auto name = fused ? "MLIR_AIE" : "ATTN" + std::to_string(j);
    stage.kernel = xrt::kernel(context, name);
    auto instr_v = test_utils::load_instr_binary(std::string(argv[arg + j]) +
                                                 "/insts.txt");
    size_t input_bytes = first ? head_bytes : matrix_bytes;
    if (fused)
      input_bytes += head_bytes; // Q and V share the first buffer.
    stage.prepare_buffers(device, instr_v, input_bytes,
                          last ? head_bytes : matrix_bytes,
                          first || last ? head_bytes : 0);
  }

  std::ofstream csv;
  if (!verify) {
    csv.open("trials.csv");
    csv << std::fixed << std::setprecision(3)
        << "trial,total_us,kernel_us,copy_us,sync_us,other_us\n";
  }

  constexpr int warmups = 200, trials = 1000;
  const int iterations = verify ? 2 : warmups + trials;
  auto &first = stages.front();
  auto bufV = fused ? first.bufIn0 + head_bytes : stages.back().bufIn2;
  for (int i = 0; i < iterations; ++i) {
    double kernel = 0, copy = 0, sync = 0;
    char *output = nullptr;
    auto start = Clock::now();
    std::memcpy(first.bufIn0, q.data(), head_bytes);
    std::memcpy(first.bufIn2, k.data(), head_bytes);
    std::memcpy(bufV, v.data(), head_bytes);
    for (auto &stage : stages) {
      if (output) {
        auto before = Clock::now();
        std::memcpy(stage.bufIn0, output, matrix_bytes);
        copy += elapsed(before);
      }

      auto before = Clock::now();
      stage.bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      if (stage.bo_in2)
        stage.bo_in2.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      sync += elapsed(before);
      kernel += stage.launch();
      before = Clock::now();
      stage.bo_out1.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      sync += elapsed(before);
      output = stage.bufOut1;
    }
    double total = elapsed(start);
    if (i >= warmups)
      csv << i - warmups + 1 << ',' << total << ',' << kernel << ',' << copy
          << ',' << sync << ',' << total - kernel - copy - sync << '\n';
  }
  if (verify)
    std::ofstream("O.data", std::ios::binary)
        .write(stages.back().bufOut1, head_bytes);
}
