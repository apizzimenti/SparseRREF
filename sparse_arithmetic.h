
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

			virtual inline T add(const T& a, const T& b) = 0;
			virtual inline T subtract(const T& a, const T& b) = 0;

			virtual inline T multiply(const T& a, const T& b) = 0;
			virtual inline T multiply(const T& a, const T& b, const T& precomp) = 0;

			virtual inline T negate(const T& a) = 0;
			virtual inline T invert(const T& a) = 0;

			virtual inline void rescale(sparse_vec<T,index_t>& X, const T& a) = 0;
	};


	template <typename T, typename index_t>
	struct Cached: public Arithmetic<T,index_t> {
		public:
			Cached() { };

			inline T add(const T& a, const T& b) { return this->addition[a][b]; }
			inline T subtract(const T& a, const T& b) { return this->addition[a][this->negation[b]]; }

			inline T multiply(const T& a, const T& b) { return this->multiplication[a][b]; }
			inline T multiply(const T& a, const T& b, const T& precomp) { return this->multiply(a, b); };

			inline T negate(const T& a) { return this->negation[a]; }
			inline T invert(const T& a) { return this->inversion[a]; }

			inline void rescale (sparse_vec<T,index_t>& X, const T& a) {
				if (a == 1) return;
				for (size_t i=0; i < X.nnz(); i++) X.entries[i] = this->multiply(a, X.entries[i]);
			}
	};


	template <typename Field, typename T, typename index_t>
	struct FLINT: public Arithmetic<T,index_t> {
		public:
			Field F;

			FLINT() { };
			FLINT(const Field& F) : F(F) { };

			inline T add(const T& a, const T& b) { return _nmod_add(a, b, this->F.mod); }
			inline T subtract(const T& a, const T& b) { return _nmod_sub(a, b, this->F.mod); }

			inline T multiply(const T& a, const T& b) { return nmod_mul(a, b, this->F.mod); }
			inline T multiply(const T& a, const T& b, const T& precomp) { return n_mulmod_shoup(a, b, precomp, this->F.mod); }

			inline T negate(const T& a) { return scalar_neg(a, this->F.mod); }
			inline T invert(const T& a) { return scalar_inv(a, this->F.mod); }

			inline void rescale(sparse_vec<T,index_t>& X, const T& a) {
				sparse_vec_rescale(X, a, this->F);
			}
	};


	template <typename T, typename index_t>
	struct Boolean: public Arithmetic<T,index_t> {
		public:
			Boolean() { };

			inline T add(const bool& a, const bool& b) { return a!=b; }
			inline T subtract(const bool& a, const bool& b) { return add(a,b); }

			inline T multiply(const bool& a, const bool& b) { return a&b; }
			inline T multiply(const bool& a, const bool& b, const bool& precomp) { return multiply(a,b); }

			inline T negate(const bool& a) { return a; }
			inline T invert(const bool& a) { return a == false; }

			inline void rescale(sparse_vec<bool,index_t>& X, const bool& a) {
				if (a == false) X.zero();
			}
	};
}

