
#ifndef SPARSE_MAT_HELPERS
#define SPARSE_MAT_HELPERS

namespace SparseRREF::helpers {
	// Method 3 keeps the contribution of earlier pivot rows to each column.
	// Those rows leave the transpose but will participate in back substitution.
	struct mutual_pivot_column {
		int64_t weight = 0;
		size_t frozen_nnz = 0;
		size_t nnz = 0;
		size_t owner = SIZE_MAX;
	};

	// For a pivot column, the rows holding a nonzero in it. Only the pivot columns are built:
	// the pivot rows are counted into them over one split, then written in the same
	// split. The counters are indexed by block, not by thread -- the pool may schedule the two
	// passes differently.
	template <typename index_t>
	struct pivot_transpose_t {
		std::vector<index_t> cols; // the pivot columns, increasing
		std::vector<index_t> data; // the rows holding cols[o], in cols order
		std::vector<size_t> ptr;   // ptr[o] .. ptr[o + 1] is the range of cols[o]

		// the rows holding column c, empty when c is not a pivot column
		std::span<const index_t> rows_of(const index_t c) const {
			const auto it = std::lower_bound(cols.begin(), cols.end(), c);
			if (it == cols.end() || *it != c)
				return {};
			const size_t o = (size_t)(it - cols.begin());
			return std::span<const index_t>(data.data() + ptr[o], ptr[o + 1] - ptr[o]);
		}
	};


	// A set of column indices supporting O(1) insert/erase/test/enumeration. On top
	// of the plain bit_array we keep an exact counter (so nnz() is O(1)) and a bitmap
	// with one bit per *word* of the bit_array that may be non-empty, so that the
	// final enumeration only visits the words that were touched instead of the whole
	// ncol/64 range. The word summary is only ever set, never cleared (clearing it
	// would need a branch on every erase); a stale bit is harmless because the
	// enumeration skips empty words and clears the summary on the way out.
	struct alignas(64) nonzero_cols {
		bit_array bits;
		bit_array word_bits;
		size_t nz = 0;

		explicit nonzero_cols(size_t ncol) : bits(ncol), word_bits((ncol >> 6) + 1) {}

		void clear() {
			bits.clear();
			word_bits.clear();
			nz = 0;
		}

		void insert(const size_t val) {
			auto idx = val >> 6;
			bits.data[idx] |= mask_table[val & 63];
			word_bits.data[idx >> 6] |= mask_table[idx & 63];
			nz++;
		}

		void erase(const size_t val) {
			bits.erase(val);
			nz--;
		}

		void xor_insert(const size_t val) {
			if (bits.test(val)) {
				bits.erase(val);
				nz--;
			}
			else {
				insert(val);
			}
		}

		bool test(const size_t val) const {
			return bits.test(val);
		}

		size_t nnz() const {
			return nz;
		}

		// visit(pos, index) in increasing index order, clearing the structure on the way out
		template <typename Fn>
		void enumerate_and_clear(Fn&& visit) {
			size_t pos = 0;
			auto& wdata = word_bits.data;
			for (size_t i = 0; i < wdata.size(); i++) {
				uint64_t wb = wdata[i];
				if (wb == 0)
					continue;
				wdata[i] = 0;
				while (wb) {
					auto idx = (i << 6) + ctz(wb);
					wb &= wb - 1;
					uint64_t word = bits.data[idx];
					bits.data[idx] = 0;
					auto base = idx << 6;
					while (word) {
						visit(pos, base + ctz(word));
						pos++;
						word &= word - 1;
					}
				}
			}
			nz = 0;
		}

		// write the set indices in increasing order into ptr, then clear the structure
		template <typename T>
		void nonzero_and_clear(T* ptr) {
			enumerate_and_clear([&](const size_t pos, const size_t idx) { ptr[pos] = (T)idx; });
		}

		// the same, picking the values of src up in the same pass and resetting those slots: the
		// reset is a store to a line the read just brought in, so it is free, and it keeps the
		// rule "the cache is zero outside the set" for every caller
		template <typename T, typename V>
		void nonzero_and_clear(T* ptr, V* src, V* vals) {
			enumerate_and_clear([&](const size_t pos, const size_t idx) {
				ptr[pos] = (T)idx;
				vals[pos] = src[idx];
				src[idx] = 0;
				});
		}
	};


	// The per thread dense cache of one output row: a slot is always written before it is read
	// (an entry that the set does not hold stores a 0 in its slot), so a trivially constructible
	// T is taken raw -- the ncol * nthreads zeros used to dominate a wide product. Over QQ the
	// slot has to be constructed before it can be assigned, so that field keeps the vector.
	template <typename T>
	struct dense_cache_t {
		T* ptr = nullptr;
		std::vector<T> zeroed;

		explicit dense_cache_t(const size_t n) {
			if constexpr (std::is_trivially_constructible_v<T>)
				ptr = s_malloc<T>(n);
			else {
				zeroed = std::vector<T>(n);
				ptr = zeroed.data();
			}
		}
		~dense_cache_t() {
			if constexpr (std::is_trivially_constructible_v<T>)
				s_free(ptr);
		}
		dense_cache_t(const dense_cache_t&) = delete;
		dense_cache_t& operator=(const dense_cache_t&) = delete;

		T* data() { return ptr; }
	};

	// a helper class to store the buffer for schur_complete
	// it is used to avoid frequent memory allocation and deallocation
	template <typename T, typename index_t>
	struct schur_helper_buffer {
		size_t nthreads = 0;
		size_t ncol = 0;
		std::vector<T> cache_densed_mat;
		std::vector<nonzero_cols> nonzero_cs;
		std::vector<std::vector<index_t>> add_lists;
		std::vector<std::vector<index_t>> remove_lists;

		// Default constructor so we don't have to initialize at first
		schur_helper_buffer() = default;

		schur_helper_buffer(size_t nthreads_, size_t ncol_) : nthreads(nthreads_), ncol(ncol_) {
			cache_densed_mat = std::vector<T>(nthreads * ncol);
			nonzero_cs = std::vector<nonzero_cols>(nthreads, nonzero_cols(ncol));
			add_lists = std::vector<std::vector<index_t>>(nthreads);
			remove_lists = std::vector<std::vector<index_t>>(nthreads);
		}

		void alloc(size_t nthreads_, size_t ncol_) {
			nthreads = nthreads_;
			ncol = ncol_;

			cache_densed_mat = std::vector<T>(nthreads * ncol);
			nonzero_cs = std::vector<nonzero_cols>(nthreads, nonzero_cols(ncol));
			add_lists = std::vector<std::vector<index_t>>(nthreads);
			remove_lists = std::vector<std::vector<index_t>>(nthreads);
		}

		~schur_helper_buffer() = default;
		schur_helper_buffer(const schur_helper_buffer&) = delete;
		schur_helper_buffer& operator=(const schur_helper_buffer&) = delete;
		schur_helper_buffer(schur_helper_buffer&&) = default;
		schur_helper_buffer& operator=(schur_helper_buffer&&) = default;
	};

	// define a helper struct to store temporary variables for single-threaded schur_complete
	// pointers are used to avoid copying large data structures
	// but do not manage the memory of the pointers directly, the caller should manage the memory of the pointers
	template <typename T, typename index_t>
	struct schur_helper {
		T* cache_densed_vec = nullptr;
		nonzero_cols* nonzero_c = nullptr;
		std::vector<index_t>* add_list = nullptr;
		std::vector<index_t>* remove_list = nullptr;

		schur_helper(schur_helper_buffer<T, index_t>& buffer, size_t thread_id) {
			cache_densed_vec = buffer.cache_densed_mat.data() + thread_id * buffer.ncol;
			nonzero_c = &buffer.nonzero_cs[thread_id];
			add_list = &buffer.add_lists[thread_id];
			remove_list = &buffer.remove_lists[thread_id];
		}
	};

	// The strategy of the Schur update below. The dense one asks the set of the columns present in the
	// row about every pivot column; the buffered one keeps a histogram of that set, so that an absent
	// pivot column is rejected with one read of a small array before the set is consulted. The dense
	// case uses an empty filter, so its loop compiles to exactly what it was before.
	struct no_pivot_filter {
		bool absent(const size_t) const { return false; }
		void add(const size_t) {}
		void remove(const size_t) {}
	};


	template <size_t buffer_bit>
	struct pivot_histogram {
		static constexpr size_t buffer_size = (size_t)1 << buffer_bit;
		std::array<size_t, buffer_size> buffer = { 0 };

		bool absent(const size_t c) const { return buffer[c % buffer_size] == 0; }
		void add(const size_t ind) { buffer[ind % buffer_size]++; }
		void remove(const size_t ind) { buffer[ind % buffer_size]--; }
	};
}

#endif
