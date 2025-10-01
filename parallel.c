/*
 *  Name: Amadeu Behrend
 *  UID: 706390339
 */

#include <stdlib.h>
#include <omp.h>

#include "utils.h"
#include "parallel.h"

/*
 *  PHASE 1: compute the mean pixel value
 *  This code is buggy! Find the bug and speed it up.
 */
void mean_pixel_parallel(const uint8_t img[][NUM_CHANNELS], int num_rows, int num_cols, double mean[NUM_CHANNELS])
{
    int row, col, ch;
    long count = num_rows * num_cols;
    long tempMean = 0;

#pragma omp parallel for firstprivate(tempMean)
    for (ch = 0; ch < NUM_CHANNELS; ch++)
    {
        mean[ch] = 0;
        tempMean = 0;
        for (row = 0; row < num_rows; row++)
        {
            int rowInd = row * num_cols;
            for (col = 0; col < num_cols; col++)
            {
                tempMean += img[rowInd + col][ch];
            }
        }

        mean[ch] = tempMean;
    }

    for (ch = 0; ch < NUM_CHANNELS; ch++)
    {
        mean[ch] /= count;
    }
}

/*
 *  PHASE 2: convert image to grayscale and record the max grayscale value along with the number of times it appears
 *  This code is NOT buggy, just sequential. Speed it up.
 */
void grayscale_parallel(const uint8_t img[][NUM_CHANNELS], int num_rows, int num_cols, uint32_t grayscale_img[][NUM_CHANNELS], uint8_t *max_gray, uint32_t *max_count)
{
    int row, col;
    int global_gray = 0;
    int global_count = 0;
    #pragma omp parallel 
    {
        int threadMax = 0;
        int threadCount = 0;
        #pragma omp for collapse(2) nowait
        for (row = 0; row < num_rows; row++)
        {
            for (col = 0; col < num_cols; col++)
            {
                int ind = row * num_cols + col;
                int sum = img[ind][0] + img[ind][1] + img[ind][2];

                int pixel_avg = sum / NUM_CHANNELS;
                grayscale_img[ind][0] = pixel_avg;
                grayscale_img[ind][1] = pixel_avg;
                grayscale_img[ind][2] = pixel_avg;

                if (pixel_avg == threadMax)
                {
                    threadCount += 3;
                }
                else if (pixel_avg > threadMax)
                {
                    threadMax = pixel_avg;
                    threadCount = 3;
                }
            }
        }
        int max_val = global_gray;
        int max_num = global_count;
        char update = 0;

        if (threadMax > max_val) {
            max_val = threadMax;
            max_num = threadCount;
            update = 1;
        }
        else if (threadMax == max_val) {
                max_num += threadCount;
                update = 1;
        }
        if (update) {
            #pragma omp atomic write
            global_gray = max_val;
            #pragma omp atomic write
            global_count = max_num;
        }
        
    }
    *max_count = global_count;
    *max_gray = global_gray;
}

/*
 *  PHASE 3: perform convolution on image
 *  This code is NOT buggy, just sequential. Speed it up.
 */
void convolution_parallel(const uint8_t padded_img[][NUM_CHANNELS], int num_rows, int num_cols, const uint32_t kernel[], int kernel_size, uint32_t convolved_img[][NUM_CHANNELS])
{
    int row, col, ch, kernel_row, kernel_col;
    int kernel_norm, i;
    int conv_rows, conv_cols;

    // compute kernel normalization factor
    kernel_norm = 0;
    #pragma omp parallel for reduction(+:kernel_norm)
    for (i = 0; i < kernel_size * kernel_size; i++)
    {
        kernel_norm += kernel[i];
    }

    // compute dimensions of convolved image
    conv_rows = num_rows - kernel_size + 1;
    conv_cols = num_cols - kernel_size + 1;

    // perform convolution
    #pragma omp parallel for collapse(3)
    for (ch = 0; ch < NUM_CHANNELS; ch++)
    {
        for (row = 0; row < conv_rows; row++)
        {
            for (col = 0; col < conv_cols; col++)
            {
                int imgInd = row * conv_cols + col;
                convolved_img[imgInd][ch] = 0;
                for (kernel_col = 0; kernel_col < kernel_size; kernel_col++)
                {
                    for (kernel_row = 0; kernel_row < kernel_size; kernel_row++)
                    {
                        convolved_img[imgInd][ch] += padded_img[(row + kernel_row) * num_cols + col + kernel_col][ch] * kernel[kernel_row * kernel_size + kernel_col];
                    }
                }
                convolved_img[imgInd][ch] /= kernel_norm;
            }
        }
    }
}