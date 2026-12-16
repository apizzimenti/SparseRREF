
#pragma once

#include <cmath>
#include <vector>
#include <flint/nmod.h>

#include "sparse_vec.h"

namespace SparseRREF {
	/**
	 * @brief Field type.
	 */
	typedef field_t Field;

	/**
	 * @brief Arithmetic interface.
	 * 
	 */
	template <typename T, typename index_t>
	struct Arithmetic {
		public:
			Arithmetic() { };

			virtual inline T add(const T& a, const T& b, const Field& F) = 0;
			virtual inline T subtract(const T& a, const T& b, const Field& F) = 0;

			virtual inline T multiply(const T& a, const T& b, const Field& F) = 0;
			virtual inline T multiply(const T& a, const T& b, const T& precomp, const Field& F) = 0;

			virtual inline T negate(const T& a, const Field& F) = 0;
			virtual inline T invert(const T& a, const Field& F) = 0;

			virtual inline void vectorRescale(sparse_vec<T,index_t>& u, const T& a, const Field& F) = 0;
			virtual inline void vectorAdd(sparse_vec<T,index_t>& u, sparse_vec<T,index_t>& v, const Field& F) = 0;
			virtual inline int vectorSubtractAndMultiply(sparse_vec<T,index_t>& u, sparse_vec<T,index_t>& b, const T& a, const Field& F) = 0;
	};


	template <typename T, typename index_t>
	struct FLINT: public Arithmetic<T,index_t> {
		public:

			FLINT() : Arithmetic<T,index_t>() { };

			inline T add(const T& a, const T& b, const Field& F) override {
				return _nmod_add(a, b, F.mod);
			}

			inline T subtract(const T& a, const T& b, const Field& F) override {
				return _nmod_sub(a, b, F.mod);
			}

			inline T multiply(const T& a, const T& b, const Field& F) override {
				return nmod_mul(a, b, F.mod);
			}

			inline T multiply(
				const T& a, 
				const T& b,
				const T& precomp,
				const Field& F
			) override {
				return n_mulmod_shoup(a, b, precomp, F.mod.n);
			}

			inline T negate(const T& a, const Field& F) override {
				return _nmod_sub(0, a, F.mod);
			}

			inline T invert(const T& a, const Field& F) override {
				return nmod_inv(a, F.mod);
			}

			inline void vectorRescale(
				sparse_vec<T,index_t>& u,
				const T& a,
				const Field& F
			) override {
				if (a == 1) return;
				else {
					T precomp = n_mulmod_precomp_shoup(a, F.mod.n);
					for (size_t i = 0; i < u.nnz(); i++) {
						u.entries[i] = n_mulmod_shoup(a, u.entries[i], precomp, F.mod.n);
					}
				}
			}

			inline void vectorAdd(
				sparse_vec<T,index_t>& u,
				sparse_vec<T,index_t>& v,
				const Field& F
			) override {
				sparse_vec_add(u, v, F.mod);
			}

			inline int vectorSubtractAndMultiply(
				sparse_vec<T,index_t>& X,
				sparse_vec<T,index_t>& Y,
				const T& a,
				const Field& F
			) override {
				return snmod_vec_add_mul(X, Y, negate(a, F), F.mod);
			}
	};
}

