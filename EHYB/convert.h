#ifndef CONVERT_H 
#define CONVERT_H 
#include "spmv.h"
#include "kernel.h"

static inline int get_blocks_rodr(const int* boundary, 
		const int block_size){
	int block_num = 0;
	for(int i = 0; i < block_size; ++i){
		int partRows = boundary[i + 1] - boundary[i];
		block_num += ceil((float) partRows/threadELL);	
	}	
	return block_num;
}


void COO2EHYB(matrixCOO* inputMatrix,
		matrixEHYB* outputMatrix,
		int* sizeBlockELL,
		int* sizeER);

// Like COO2EHYB but also fills csr_to_ehyb_map (caller allocs, init to -1)
void COO2EHYBWithMap(matrixCOO* inputMatrix,
		matrixEHYB* outputMatrix,
		int* csr_to_ehyb_map,
		int* sizeBlockELL_out,
		int* sizeER_out);

//void matrix_vectorHYB(struct abc inputMatrix);
#endif
