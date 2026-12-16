
#pragma once

#include <vector>
#include <flint/nmod.h>

#include "sparse_vec.h"

namespace SparseRREF {
	/**
	 * @brief Arithmetic interface.
	 * 
	 */
	template <typename T, typename index_t>
	struct Arithmetic {
		public:
			field_t F;

			Arithmetic() { };
			Arithmetic(field_t F) : F(F) { };

			virtual inline T add(const T& a, const T& b) = 0;
			virtual inline T subtract(const T& a, const T& b) = 0;

			virtual inline T multiply(const T& a, const T& b) = 0;
			virtual inline T multiply(const T& a, const T& b, const T& precomp) = 0;

			virtual inline T negate(const T& a) = 0;
			virtual inline T invert(const T& a) = 0;

			virtual inline void vectorRescale(sparse_vec<T,index_t>& X, const T& a) = 0;
			virtual inline void vectorAdd(sparse_vec<T,index_t>& X, sparse_vec<T,index_t>& Y) = 0;
			virtual inline int vectorSubtractAndMultiply(sparse_vec<T,index_t>& X, sparse_vec<T,index_t>& Y, const T& a) = 0;
	};


	template <typename T, typename index_t>
	struct FLINT: public Arithmetic<T,index_t> {
		public:

			FLINT() { };
			FLINT(field_t F) : Arithmetic<T,index_t>(F) { };

			inline T add(const T& a, const T& b) { return _nmod_add(a, b, this->F.mod); }
			inline T subtract(const T& a, const T& b) { return _nmod_sub(a, b, this->F.mod); }

			inline T multiply(const T& a, const T& b) { return nmod_mul(a, b, this->F.mod); }
			inline T multiply(const T& a, const T& b, const T& precomp) { return n_mulmod_shoup(a, b, precomp, this->F.mod.n); }

			inline T negate(const T& a) { return _nmod_sub(0, a, this->F.mod); }
			inline T invert(const T& a) { return nmod_inv(a, this->F.mod); }

			inline void vectorRescale(sparse_vec<T,index_t>& u, const T& a) {
				if (a == 1) return;
				else {
					T precomp = n_mulmod_precomp_shoup(a, this->F.mod.n);
					for (size_t i = 0; i < u.nnz(); i++) {
						u.entries[i] = multiply(a, u.entries[i], precomp);
					}
				}
			}

			inline void vectorAdd(sparse_vec<T,index_t>& u, sparse_vec<T,index_t>& v) {
				sparse_vec_add(u, v, this->F.mod);
			}

			inline int vectorSubtractAndMultiply(
				sparse_vec<T,index_t>& X,
				sparse_vec<T,index_t>& Y,
				const T& a
			) {
				return snmod_vec_add_mul(X, Y, negate(a), this->F.mod);
			}
	};
}

