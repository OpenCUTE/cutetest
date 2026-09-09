// Evaluate one 256- or 512-bit FPE operation using the same C-model as
// rtl_cmodel_compare.
// Inputs are raw little-endian bytes, matching the C-model binary dump files.

#include "gendata.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

bool decode_hex_byte(char high, char low, uint8_t* value) {
  const auto hex_value = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const int hi = hex_value(high);
  const int lo = hex_value(low);
  if (hi < 0 || lo < 0) return false;
  *value = static_cast<uint8_t>((hi << 4) | lo);
  return true;
}

bool parse_hex_bytes(const char* text, std::vector<uint8_t>* bytes) {
  const size_t length = std::strlen(text);
  if ((length % 2) != 0) return false;
  bytes->resize(length / 2);
  for (size_t index = 0; index < bytes->size(); ++index) {
    if (!decode_hex_byte(text[index * 2], text[index * 2 + 1], &(*bytes)[index])) {
      return false;
    }
  }
  return true;
}

bool parse_u32_hex(const char* text, uint32_t* value) {
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(text, &end, 16);
  if (!end || *end != '\0' || parsed > 0xffffffffUL) return false;
  *value = static_cast<uint32_t>(parsed);
  return true;
}

bool evaluate(const MmaDescriptor& desc, int bitsize, uint32_t c_bits,
              uint8_t* a_data, uint8_t* b_data,
              uint8_t* a_scale_data, uint8_t* b_scale_data,
              uint32_t* result_bits) {
  const int operand_bytes = bitsize / 8;
  int32_t c_value = static_cast<int32_t>(c_bits);
  const int size = physical_elem_count_for_desc_bitsize(desc, bitsize);
  int32_t result = 0;

  if (desc.uses_scale) {
    const int scale_file_count = valid_scale_count_for_desc_bitsize(desc, bitsize);
    const int scale_size = scale_storage_size_for_desc(desc);
    std::vector<int8_t> a_scale(scale_size, 0);
    std::vector<int8_t> b_scale(scale_size, 0);
    rebuild_scale_array_for_replay(reinterpret_cast<const int8_t*>(a_scale_data),
                                   scale_file_count, scale_size, a_scale.data());
    rebuild_scale_array_for_replay(reinterpret_cast<const int8_t*>(b_scale_data),
                                   scale_file_count, scale_size, b_scale.data());
    broadcast_single_scale_for_mixed_desc(desc, a_scale.data(), scale_file_count,
                                          scale_size);
    broadcast_single_scale_for_mixed_desc(desc, b_scale.data(), scale_file_count,
                                          scale_size);
    normalize_mxf4_scale_array_for_topology(desc.id, a_scale.data(), scale_size);
    normalize_mxf4_scale_array_for_topology(desc.id, b_scale.data(), scale_size);
    result = mymac_scale(a_data, a_scale.data(), b_data, b_scale.data(),
                         &c_value, size, desc.id);
  } else {
    result = mymac(a_data, b_data, &c_value, size, desc.id, false);
  }

  *result_bits = static_cast<uint32_t>(result);
  return true;
}

int run_batch(int argc, char** argv) {
  if (argc != 8) {
    std::fprintf(stderr,
                 "usage: %s --batch DTYPE BITSIZE SEGMENTS INPUT_BIN OUTPUT_BIN CASES\n",
                 argv[0]);
    return 2;
  }

  const int dtype = std::atoi(argv[2]);
  const int bitsize = std::atoi(argv[3]);
  const int segments = std::atoi(argv[4]);
  const int cases = std::atoi(argv[7]);
  const MmaDescriptor* desc = mma_get_descriptor(dtype);
  if (!desc || (bitsize != 256 && bitsize != 512) || segments <= 0 || cases <= 0) {
    std::fprintf(stderr, "invalid batch dtype=%d bitsize=%d segments=%d cases=%d\n",
                 dtype, bitsize, segments, cases);
    return 2;
  }

  std::ifstream input(argv[5], std::ios::binary);
  std::ofstream output(argv[6], std::ios::binary | std::ios::trunc);
  if (!input || !output) {
    std::fprintf(stderr, "unable to open batch input or output file\n");
    return 2;
  }

  const int operand_bytes = bitsize / 8;
  const int scale_bytes =
      desc->uses_scale ? valid_scale_count_for_desc_bitsize(*desc, bitsize) : 0;
  std::vector<uint8_t> a(operand_bytes);
  std::vector<uint8_t> b(operand_bytes);
  std::vector<uint8_t> a_scale(scale_bytes);
  std::vector<uint8_t> b_scale(scale_bytes);

  for (int case_index = 0; case_index < cases; ++case_index) {
    uint32_t result_bits = 0;
    input.read(reinterpret_cast<char*>(&result_bits), sizeof(result_bits));
    if (!input) {
      std::fprintf(stderr, "short read of initial C for case %d\n", case_index);
      return 2;
    }

    for (int segment = 0; segment < segments; ++segment) {
      input.read(reinterpret_cast<char*>(a.data()), operand_bytes);
      input.read(reinterpret_cast<char*>(b.data()), operand_bytes);
      if (scale_bytes != 0) {
        input.read(reinterpret_cast<char*>(a_scale.data()), scale_bytes);
        input.read(reinterpret_cast<char*>(b_scale.data()), scale_bytes);
      }
      if (!input) {
        std::fprintf(stderr, "short read of input for case %d segment %d\n",
                     case_index, segment);
        return 2;
      }
      if (!evaluate(*desc, bitsize, result_bits, a.data(), b.data(),
                    a_scale.data(), b_scale.data(), &result_bits)) {
        return 2;
      }
    }

    output.write(reinterpret_cast<const char*>(&result_bits), sizeof(result_bits));
    if (!output) {
      std::fprintf(stderr, "failed to write result for case %d\n", case_index);
      return 2;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--batch") == 0) {
    return run_batch(argc, argv);
  }

  if (argc != 8) {
    std::fprintf(stderr,
                 "usage: %s DTYPE BITSIZE C_HEX A_HEX B_HEX ASCALE_HEX BSCALE_HEX\n",
                 argv[0]);
    return 2;
  }

  const int dtype = std::atoi(argv[1]);
  const int bitsize = std::atoi(argv[2]);
  const MmaDescriptor* desc = mma_get_descriptor(dtype);
  if (!desc || (bitsize != 256 && bitsize != 512)) {
    std::fprintf(stderr, "unsupported dtype=%d or bitsize=%d\n", dtype, bitsize);
    return 2;
  }

  uint32_t c_bits = 0;
  std::vector<uint8_t> a;
  std::vector<uint8_t> b;
  std::vector<uint8_t> a_scale_file;
  std::vector<uint8_t> b_scale_file;
  if (!parse_u32_hex(argv[3], &c_bits) || !parse_hex_bytes(argv[4], &a) ||
      !parse_hex_bytes(argv[5], &b) || !parse_hex_bytes(argv[6], &a_scale_file) ||
      !parse_hex_bytes(argv[7], &b_scale_file)) {
    std::fprintf(stderr, "invalid hexadecimal input\n");
    return 2;
  }

  const int operand_bytes = bitsize / 8;
  if (static_cast<int>(a.size()) != operand_bytes ||
      static_cast<int>(b.size()) != operand_bytes) {
    std::fprintf(stderr, "A/B must each contain %d raw bytes\n", operand_bytes);
    return 2;
  }

  if (desc->uses_scale) {
    const int scale_file_count = valid_scale_count_for_desc_bitsize(*desc, bitsize);
    if (static_cast<int>(a_scale_file.size()) != scale_file_count ||
        static_cast<int>(b_scale_file.size()) != scale_file_count) {
      std::fprintf(stderr, "scale input must contain %d bytes per operand\n", scale_file_count);
      return 2;
    }
  }

  uint32_t result_bits = 0;
  if (!evaluate(*desc, bitsize, c_bits, a.data(), b.data(), a_scale_file.data(),
                b_scale_file.data(), &result_bits)) {
    return 2;
  }
  std::printf("%08x\n", result_bits);
  return 0;
}
