#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <iostream>

namespace py = pybind11;


void softmax_regression_epoch_cpp(const float *X, const unsigned char *y,
								  float *theta, size_t m, size_t n, size_t k,
								  float lr, size_t batch)
{
    /**
     * A C++ version of the softmax regression epoch code.  This should run a
     * single epoch over the data defined by X and y (and sizes m,n,k), and
     * modify theta in place.  Your function will probably want to allocate
     * (and then delete) some helper arrays to store the logits and gradients.
     *
     * Args:
     *     X (const float *): pointer to X data, of size m*n, stored in row
     *          major (C) format
     *     y (const unsigned char *): pointer to y data, of size m
     *     theta (float *): pointer to theta data, of size n*k, stored in row
     *          major (C) format
     *     m (size_t): number of examples
     *     n (size_t): input dimension
     *     k (size_t): number of classes
     *     lr (float): learning rate / SGD step size
     *     batch (int): SGD minibatch size
     *
     * Returns:
     *     (None)
     */

    /// BEGIN YOUR CODE
    auto mul = [&](const float *a, const float *b, int N, int M, int K) -> float* {
        // a N * M
        // b M * K
        // c N * K
        float *c = new float[N * K]();
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < M; ++j)
                for (int k = 0; k < K; ++k)
                    c[i * K + k] += a[i * M + j] * b[j * K + k];
        return c;
    };
    auto softmax = [&](float *z, int N, int M) {
        for (int i = 0; i < N; ++i) {
            float mxz = z[i * M], sum = 0;
            for (int j = 0; j < M; ++j)
                mxz = std::max(mxz, z[i * M + j]);
            for (int j = 0; j < M; ++j)
                sum += std::exp(z[i * M + j] - mxz);
            for (int j = 0; j < M; ++j)
                z[i * M + j] = std::exp(z[i * M + j] - mxz) / sum;
        }
    };
    for (int s = 0; s < m; s += batch) {
        // int t = s + batch;
        float *z = mul(X + s * n, theta, batch, n, k);
        softmax(z, batch, k);
        for (int i = 0; i < batch; ++i)
            z[i * k + y[s + i]] -= 1;
        float *xt = new float[batch * n]();
        for (int i = 0; i < batch; ++i)
            for (int j = 0; j < n; ++j)
                xt[j * batch + i] = X[(s + i) * n + j];
        float *loss = mul(xt, z, n, batch, k);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < k; ++j)
                theta[i * k + j] -= loss[i * k + j] * lr / batch;
        delete[] loss;
        delete[] xt;
        delete[] z;
    }
    /// END YOUR CODE
}


/**
 * This is the pybind11 code that wraps the function above.  It's only role is
 * wrap the function above in a Python module, and you do not need to make any
 * edits to the code
 */
PYBIND11_MODULE(simple_ml_ext, m) {
    m.def("softmax_regression_epoch_cpp",
    	[](py::array_t<float, py::array::c_style> X,
           py::array_t<unsigned char, py::array::c_style> y,
           py::array_t<float, py::array::c_style> theta,
           float lr,
           int batch) {
        softmax_regression_epoch_cpp(
        	static_cast<const float*>(X.request().ptr),
            static_cast<const unsigned char*>(y.request().ptr),
            static_cast<float*>(theta.request().ptr),
            X.request().shape[0],
            X.request().shape[1],
            theta.request().shape[1],
            lr,
            batch
           );
    },
    py::arg("X"), py::arg("y"), py::arg("theta"),
    py::arg("lr"), py::arg("batch"));
}
