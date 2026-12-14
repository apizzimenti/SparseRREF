
#pragma once

#include <vector>
#include <flint/nmod.h>

#include "sparse_vec.h"

namespace SparseRREF {
	template <typename T>
	using Table = std::vector<std::vector<T>>;

	template <typename T>
	using Lookup = std::vector<T>;

	/**
	 * @brief Arithmetic interface.
	 * 
	 */
	template <typename T, typename index_t>
	struct Arithmetic {
		public:
			Table<T> addition;
			Table<T> multiplication;
			Lookup<T> negation;
			Lookup<T> inversion;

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
			virtual inline int vectorSubtractAndMultiply(sparse_vec<T,index_t>&X, const sparse_vec<T,index_t>& Y, const T& a) = 0;
	};


	template <typename T, typename index_t>
	struct FLINT: public Arithmetic<T,index_t> {
		public:

			FLINT() { };
			FLINT(field_t F) : Arithmetic<T,index_t>(F) { };

			inline T add(const T& a, const T& b) { return _nmod_add(a, b, this->F.mod); }
			inline T subtract(const T& a, const T& b) { return _nmod_sub(a, b, this->F.mod); }

			inline T multiply(const T& a, const T& b) { return nmod_mul(a, b, this->F.mod); }
			inline T multiply(const T& a, const T& b, const T& precomp) { return n_mulmod_shoup(a, b, precomp, this->F.mod); }

			inline T negate(const T& a) { return scalar_neg(a, this->F.mod); }
			inline T invert(const T& a) { return scalar_inv(a, this->F.mod); }

			inline void vectorRescale(sparse_vec<T,index_t>& u, const T& a) {
				sparse_vec_rescale(u, a, this->F);
			}

			inline void vectorAdd(sparse_vec<T,index_t>& u, sparse_vec<T,index_t>& v) {
				sparse_vec_add(u, v, this->F);
			}

			inline int vectorSubtractAndMultiply(
				sparse_vec<T,index_t>&& X,
				const sparse_vec<T,index_t>&& Y,
				const T& a
			) {
				return snmod_vec_add_mul(X, Y, this->negate(a), this->F);
			}
	};
}

