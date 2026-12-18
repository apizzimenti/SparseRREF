
#ifndef SPARSE_MAT_ARITHMETIC
#define SPARSE_MAT_ARITHMETIC

#include "sparse_type.h"
#include "sparse_mat_helpers.h"

namespace SparseRREF {
	template <typename T, typename index_t>
	sparse_mat<T, index_t> sparse_mat_mul(
		const sparse_mat<T, index_t>& B,
		const sparse_mat<T, index_t>& C,
		const field_t& F,
		thread_pool* pool = nullptr
	) {

		sparse_mat<T, index_t> A(B.nrow, C.ncol);
		// Rational arithmetic pays for the pool at less work, but constructing every
		// worker's dense scratch must also be justified by the estimated product count.
		const size_t products = B.nnz() * (C.nrow ? C.nnz() / C.nrow : 0);
		if (pool != nullptr) {
			if constexpr (std::is_arithmetic_v<T>) {
				if (products < mul_parallel_threshold * pool->get_thread_count())
					pool = nullptr;
			}
			else {
				const size_t workers = pool->get_thread_count();
				const size_t scratch_work = A.ncol / mul_bignum_scratch_ratio
					+ (A.ncol % mul_bignum_scratch_ratio != 0);
				const size_t per_thread = std::max(mul_parallel_threshold_bignum, scratch_work);
				// Division avoids overflow in per_thread * workers. One row cannot be shared.
				if (B.nrow < 2 || workers < 2 || products / workers < per_thread)
					pool = nullptr;
			}
		}

		auto nthreads = 1;
		if (pool)
			nthreads = pool->get_thread_count();

		helpers::dense_cache_t<T> cache_densed_mat(A.ncol * nthreads);
		std::vector<helpers::nonzero_cols> nonzero_c(nthreads, nonzero_cols(A.ncol));

		auto pp = F.get_prime();

		auto method = [&](size_t id, size_t i) {
			auto& therow = B[i];
			if (therow.nnz() == 0)
				return;
			if (therow.nnz() == 1) {
				A[i] = C[therow(0)];
				sparse_vec_rescale(A[i], therow[0], F);
				return;
			}
			auto cache_dense_vec = cache_densed_mat.data() + id * A.ncol;
			// the set is empty here: nonzero_and_clear emptied it at the end of the row above
			auto& nonzero_c_vec = nonzero_c[id];

			T scalar = therow[0];
			ulong e_pr;
			if constexpr (std::is_same_v<T, ulong>) {
				e_pr = n_mulmod_precomp_shoup(scalar, pp);
			}
			for (auto [ind, val] : C[therow(0)]) {
				nonzero_c_vec.insert(ind);
				if constexpr (std::is_same_v<T, ulong>) {
					cache_dense_vec[ind] = n_mulmod_shoup(scalar, val, e_pr, pp);
				}
				else if constexpr (std::is_same_v<T, rat_t>) {
					cache_dense_vec[ind] = scalar * val;
				}
			}

			for (size_t j = 1; j < therow.nnz(); j++) {
				scalar = therow[j];
				if constexpr (std::is_same_v<T, ulong>) {
					e_pr = n_mulmod_precomp_shoup(scalar, pp);
				}
				for (auto [ind, val] : C[therow(j)]) {
					if (!nonzero_c_vec.test(ind)) {
						nonzero_c_vec.insert(ind);
						cache_dense_vec[ind] = 0;
					}
					if constexpr (std::is_same_v<T, ulong>) {
						cache_dense_vec[ind] = _nmod_add(cache_dense_vec[ind],
							n_mulmod_shoup(scalar, val, e_pr, pp), F.mod);
					}
					else if constexpr (std::is_same_v<T, rat_t>) {
						cache_dense_vec[ind] += scalar * val;
					}
					if (cache_dense_vec[ind] == 0)
						nonzero_c_vec.erase(ind);
				}
			}

			const size_t nz = nonzero_c_vec.nnz();
			A[i].reserve(nz);
			A[i].resize(nz);
			nonzero_c_vec.nonzero_and_clear(A[i].indices, cache_dense_vec, A[i].entries);
			};

		if (pool) {
			// Keep fine balance on small products without enqueuing one task per row
			// on huge matrices. Each task still writes only independent output rows.
			size_t nblocks = (B.nrow < 20 * nthreads) ? 0 : B.nrow / 10;
			if constexpr (!std::is_arithmetic_v<T>) {
				const size_t balanced = size_t(nthreads) > B.nrow / 64 ? B.nrow : size_t(64) * nthreads;
				nblocks = std::min<size_t>(B.nrow, std::max<size_t>(B.nrow / 10, balanced));
			}
			pool->detach_loop(0, B.nrow, [&](size_t i) {
				method(SparseRREF::thread_id(), i);
				}, nblocks);
			pool->wait();
		}
		else {
			for (size_t i = 0; i < B.nrow; i++)
				method(0, i);
		}

		return A;
	}

	// dot_product
	template <typename T, typename index_t>
	inline sparse_vec<T, index_t> sparse_mat_dot_sparse_vec(
		const sparse_mat<T, index_t>& mat,
		const sparse_vec<T, index_t>& vec,
		const field_t& F
	) {
		sparse_vec<T, index_t> result;

		if (vec.nnz() == 0 || mat.nnz() == 0)
			return result;

		T tmp;
		for (size_t i = 0; i < mat.nrow; i++) {
			tmp = sparse_vec_dot(mat[i], vec, F);
			if (tmp != 0)
				result.push_back(i, tmp);
		}
		return result;
	}

	template <typename T, typename index_t>
	inline sparse_vec<T, index_t> sparse_mat_dot_dense_vec(
		const sparse_mat<T, index_t>& mat,
		const T* vec,
		const field_t& F
	) {

		sparse_vec<T, index_t> result;

		if (mat.nnz() == 0)
			return result;

		T tmp = 0;
		for (size_t i = 0; i < mat.nrow; i++) {
			tmp = sparse_vec_dot_dense_vec(mat[i], vec, F);
			if (tmp != 0)
				result.push_back(i, tmp);
		}
		return result;
	}

	template <typename index_t>
	int_t sparse_mat_denominator_lcm(const sparse_mat<rat_t, index_t>& mat) {
		int_t d = 1;
		for (size_t i = 0; i < mat.nrow; i++) {
			d = Flint::LCM(d, sparse_vec_denominator_lcm(mat[i]));
		}
		return d;
	}

	
	template <typename T, typename index_t>
	static inline auto solve_row(
		size_t i,
		size_t id,
		sparse_mat<T,index_t>& mat,
		const field_t& F,
		std::vector<pivot_t<index_t>>& pivots,
		helpers::schur_helper_buffer<T,index_t>& buffer,
		std::vector<size_t>& slot,
		std::vector<index_t>& free_cols,
		const size_t& rank
	) noexcept {
		const auto [r, c] = pivots[i];
		auto& row = mat[r];
		auto& nz = buffer.nonzero_cs[id];
		auto& values = buffer.cache_densed_mat;
		const size_t base = id * buffer.ncol;

		constexpr bool binary = std::is_same_v<T, bool>;
		const auto prime = F.get_prime();

		// Copy C_i, retaining the original U_ij in the input row until writeback.
		for (size_t k = 0; k < row.nnz(); ++k) {
			const auto j = slot[row(k)];
			if (j < rank) continue;
			
			nz.insert(j - rank);
			if constexpr (!binary) values[base + j - rank] = row[k];
		}

		for (size_t k = 0; k < row.nnz(); ++k) {
			const auto j = slot[row(k)];
			if (j >= rank || j == i) continue;

			const auto [src_row, src_col] = pivots[j];
			const auto& src = mat[src_row];
			if (src.nnz() == 1) continue;

			ulong precomp;
			if constexpr (std::is_same_v<T, ulong>) precomp = n_mulmod_precomp_shoup(row[k], prime);

			for (size_t t = 0; t < src.nnz(); ++t) {
				if (src(t) == src_col) continue;

				const auto q = slot[src(t)] - rank;
				if constexpr (binary) {
					nz.xor_insert(q);
				} else {
					auto& x = values[base + q];
					const bool was_zero = x == 0;

					if constexpr (std::is_same_v<T, ulong>) x = _nmod_sub(x, n_mulmod_shoup(row[k], src[t], precomp, prime), F.mod);
					else x -= row[k] * src[t];

					if (was_zero) nz.insert(q);
					else if (x == 0) nz.erase(q);
				}
			}
		}

		const size_t count = nz.nnz() + 1;
		if (row.alloc() < count) {
			if constexpr (binary) row.reserve(count);
			else row.reserve(count, false);
		}

		row.resize(count);

		// Leave a gap for the unit pivot, even if some free columns precede it.
		size_t pivot_pos = 0;
		nz.enumerate_and_clear([&](size_t pos, size_t q) {
			if (free_cols[q] < c) ++pivot_pos;
			else ++pos;

			row(pos) = free_cols[q];

			if constexpr (!binary) {
				row[pos] = std::move(values[base + q]);
				values[base + q] = 0;
			}
		});

		row(pivot_pos) = c;
		if constexpr (!binary) row[pivot_pos] = 1;
	};
}

#endif
