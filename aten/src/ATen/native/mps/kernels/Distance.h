#pragma once
#include <c10/metal/common.h>

struct CdistBwdParams {
  long B;
  long P;
  long R;
  long D;
  float p_minus_1;
};

struct PdistFwdParams {
  uint32_t N;
  uint32_t M;
  uint32_t num_tiles;
  float p;
};

struct PdistBwdParams {
  long grad_stride;
  uint32_t N;
  uint32_t M;
  float p_minus_1;
};
