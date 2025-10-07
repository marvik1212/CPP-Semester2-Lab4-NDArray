#pragma once
#include <initializer_list>
#include <type_traits>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <stdexcept>

template< typename T, std::size_t N >
class NDArrayView;

template< typename T, std::size_t N >
class NDArrayConstView;

template< typename T, std::size_t N >
class NDArray
{
  public:
	template< typename, std::size_t >
	friend class NDArrayView;
	template< typename, std::size_t >
	friend class NDArrayConstView;
	using value_type = T;
	using size_type = std::size_t;
	using reference = T&;
	using const_reference = const T&;
	using pointer = T*;
	using const_pointer = const T*;
	using view = NDArrayView< T, N - 1 >;
	using const_view = NDArrayConstView< T, N - 1 >;

	NDArray() : sizes_{}, total_count_(0), data_(nullptr) {}

	NDArray(const NDArray& other) : sizes_(other.sizes_), total_count_(other.total_count_), data_(nullptr)
	{
		if (total_count_ > 0)
		{
			data_ = std::make_unique< T[] >(total_count_);
			std::copy(other.data_.get(), other.data_.get() + total_count_, data_.get());
		}
	}

	NDArray(NDArray&& other) noexcept :
		sizes_(std::move(other.sizes_)), total_count_(other.total_count_), data_(std::move(other.data_))
	{
		other.total_count_ = 0;
	}

	NDArray& operator=(const NDArray& other)
	{
		if (this != &other)
		{
			sizes_ = other.sizes_;
			total_count_ = other.total_count_;
			if (total_count_ > 0)
			{
				data_ = std::make_unique< T[] >(total_count_);
				std::copy(other.data_.get(), other.data_.get() + total_count_, data_.get());
			}
			else
			{
				data_.reset();
			}
		}
		return *this;
	}

	NDArray& operator=(NDArray&& other) noexcept
	{
		if (this != &other)
		{
			sizes_ = std::move(other.sizes_);
			total_count_ = other.total_count_;
			data_ = std::move(other.data_);
			other.total_count_ = 0;
		}
		return *this;
	}

	~NDArray() = default;

	NDArray(std::initializer_list< std::initializer_list< T > > init)
	{
		static_assert(N == 2, "Initializer list constructor only for N=2");
		sizes_[0] = init.size();
		sizes_[1] = init.size() ? init.begin()->size() : 0;
		total_count_ = sizes_[0] * sizes_[1];
		data_ = std::make_unique< T[] >(total_count_);
		size_type idx = 0;
		for (const auto& row : init)
		{
			if (row.size() != sizes_[1])
				throw std::invalid_argument("All rows must have the same size");
			for (const auto& val : row)
			{
				data_[idx++] = val;
			}
		}
	}

	template< typename... Sizes, typename = std::enable_if_t< sizeof...(Sizes) == N && (std::is_convertible_v< Sizes, size_type > && ...) > >
	explicit NDArray(Sizes... sizes) : sizes_{ static_cast< size_type >(sizes)... }, total_count_(1), data_(nullptr)
	{
		for (size_type s : sizes_)
			total_count_ *= s;
		if (total_count_ > 0)
			data_ = std::make_unique< T[] >(total_count_);
	}

	NDArray(const std::array< size_type, N >& sizes, const T& value) : sizes_(sizes), total_count_(1), data_(nullptr)
	{
		for (size_type s : sizes_)
			total_count_ *= s;
		if (total_count_ > 0)
		{
			data_ = std::make_unique< T[] >(total_count_);
			std::fill(data_.get(), data_.get() + total_count_, value);
		}
	}

	T& operator()(size_type i, size_type j)
	{
		static_assert(N == 2, "operator() only for N=2");
		return data_[i * sizes_[1] + j];
	}
	const T& operator()(size_type i, size_type j) const
	{
		static_assert(N == 2, "operator() only for N=2");
		return data_[i * sizes_[1] + j];
	}

	T& at(size_type i, size_type j)
	{
		static_assert(N == 2, "at() only for N=2");
		if (i >= sizes_[0] || j >= sizes_[1])
			throw std::out_of_range("NDArray::at: index out of range");
		return data_[i * sizes_[1] + j];
	}
	const T& at(size_type i, size_type j) const
	{
		static_assert(N == 2, "at() only for N=2");
		if (i >= sizes_[0] || j >= sizes_[1])
			throw std::out_of_range("NDArray::at: index out of range");
		return data_[i * sizes_[1] + j];
	}

	template< typename It >
	NDArray(It begin, It end, std::array< size_type, N > sizes) : sizes_(sizes), total_count_(1), data_(nullptr)
	{
		static_assert(N == 2, "Iterator constructor only for N=2");
		for (size_type s : sizes_)
			total_count_ *= s;
		data_ = std::make_unique< T[] >(total_count_);
		std::copy(begin, end, data_.get());
	}

	auto begin()
	{
		if constexpr (N == 1)
		{
			return data_.get();
		}
		else
		{
			return NDArrayView< T, N - 1 >(data_.get(), sub_sizes());
		}
	}
	auto end()
	{
		if constexpr (N == 1)
		{
			return data_.get() + sizes_[0];
		}
		else
		{
			return NDArrayView< T, N - 1 >(data_.get() + sizes_[0] * subarray_size(), sub_sizes());
		}
	}
	auto begin() const
	{
		if constexpr (N == 1)
		{
			return data_.get();
		}
		else
		{
			return NDArrayConstView< T, N - 1 >(data_.get(), sub_sizes());
		}
	}
	auto end() const
	{
		if constexpr (N == 1)
		{
			return data_.get() + sizes_[0];
		}
		else
		{
			return NDArrayConstView< T, N - 1 >(data_.get() + sizes_[0] * subarray_size(), sub_sizes());
		}
	}
	auto cbegin() const { return begin(); }
	auto cend() const { return end(); }

	size_type count() const { return sizes_[0]; }
	size_type total_count() const { return total_count_; }
	size_type dim() const { return N; }
	auto operator[](size_type i)
	{
		if constexpr (N == 2)
		{
			return data_.get() + i * sizes_[1];
		}
		else
		{
			return NDArrayView< T, N - 1 >(data_.get() + i * subarray_size(), sub_sizes());
		}
	}
	auto operator[](size_type i) const
	{
		if constexpr (N == 2)
		{
			return data_.get() + i * sizes_[1];
		}
		else
		{
			return NDArrayConstView< T, N - 1 >(data_.get() + i * subarray_size(), sub_sizes());
		}
	}
	template< typename SizeList >
	T& at(const SizeList& indexes)
	{
		if (indexes.size() != N)
			throw std::out_of_range("NDArray::at: wrong number of indices");
		size_type flat = 0, mul = 1;
		for (size_type d = N; d-- > 0;)
		{
			if (indexes[d] >= sizes_[d])
				throw std::out_of_range("NDArray::at: index out of range");
			flat += indexes[d] * mul;
			mul *= sizes_[d];
		}
		return data_[flat];
	}
	template< typename SizeList >
	const T& at(const SizeList& indexes) const
	{
		if (indexes.size() != N)
			throw std::out_of_range("NDArray::at: wrong number of indices");
		size_type flat = 0, mul = 1;
		for (size_type d = N; d-- > 0;)
		{
			if (indexes[d] >= sizes_[d])
				throw std::out_of_range("NDArray::at: index out of range");
			flat += indexes[d] * mul;
			mul *= sizes_[d];
		}
		return data_[flat];
	}
	bool is_equal(const NDArray& rhs) const
	{
		if (sizes_ != rhs.sizes_)
			return false;
		for (size_type i = 0; i < total_count_; ++i)
		{
			if (!(data_[i] == rhs.data_[i]))
				return false;
		}
		return true;
	}
	template< typename SizeList >
	auto reshape(const SizeList& sizes)
	{
		size_type prod = 1;
		for (auto s : sizes)
			prod *= s;
		if (prod != total_count_)
			throw std::invalid_argument("NDArray::reshape: total size mismatch");
		std::array< size_type, std::tuple_size< SizeList >::value > arr{};
		std::copy(sizes.begin(), sizes.end(), arr.begin());
		return NDArrayView< T, std::tuple_size< SizeList >::value >(data_.get(), arr);
	}

	void swap(NDArray& other) noexcept(false)
	{
		if (sizes_ != other.sizes_)
			throw std::invalid_argument("NDArray::swap: sizes mismatch");
		data_.swap(other.data_);
	}

	NDArray(const NDArrayView< T, N >& view) : sizes_(view.sizes_), total_count_(view.total_count()), data_(nullptr)
	{
		if (total_count_ > 0)
		{
			data_ = std::make_unique< T[] >(total_count_);
			std::copy(view.data_, view.data_ + total_count_, data_.get());
		}
	}

	NDArray(const NDArrayConstView< T, N >& view) :
		sizes_(view.sizes_), total_count_(view.total_count()), data_(nullptr)
	{
		if (total_count_ > 0)
		{
			data_ = std::make_unique< T[] >(total_count_);
			std::copy(view.data_, view.data_ + total_count_, data_.get());
		}
	}

  private:
	std::array< size_type, N > sizes_{};
	size_type total_count_ = 0;
	std::unique_ptr< T[] > data_;

	size_type subarray_size() const
	{
		size_type s = 1;
		for (size_type i = 1; i < N; ++i)
			s *= sizes_[i];
		return s;
	}
	std::array< size_type, N - 1 > sub_sizes() const
	{
		std::array< size_type, N - 1 > res{};
		for (size_type i = 1; i < N; ++i)
			res[i - 1] = sizes_[i];
		return res;
	}
};

template< typename T, std::size_t N >
class NDArrayView
{
  public:
	template< typename, std::size_t >
	friend class NDArray;
	using value_type = T;
	using size_type = std::size_t;
	using reference = T&;
	using pointer = T*;
	using view = NDArrayView< T, N - 1 >;
	using const_view = NDArrayConstView< T, N - 1 >;

	NDArrayView(const NDArrayView& other) = default;
	NDArrayView(NDArrayView&& other) noexcept = default;
	NDArrayView& operator=(const NDArrayView& other) = default;
	NDArrayView& operator=(NDArrayView&& other) noexcept = default;
	~NDArrayView() = default;

	NDArrayView(T* data, std::array< size_type, N > sizes) : data_(data), sizes_(sizes) {}
	NDArrayView(NDArray< T, N >& arr) : data_(arr.data_.get()), sizes_(arr.sizes_) {}
	template< typename It >
	NDArrayView(It begin, It /*end*/, std::array< size_type, N > sizes) : data_(&*begin), sizes_(sizes)
	{
	}

	view operator[](size_type i) { return view(data_ + i * subarray_size(), sub_sizes()); }
	const_view operator[](size_type i) const { return const_view(data_ + i * subarray_size(), sub_sizes()); }

	view at(size_type i)
	{
		if (i >= sizes_[0])
			throw std::out_of_range("NDArrayView::at: index out of range");
		return view(data_ + i * subarray_size(), sub_sizes());
	}
	const_view at(size_type i) const
	{
		if (i >= sizes_[0])
			throw std::out_of_range("NDArrayView::at: index out of range");
		return const_view(data_ + i * subarray_size(), sub_sizes());
	}

	size_type count() const { return sizes_[0]; }
	size_type total_count() const
	{
		size_type t = 1;
		for (size_type s : sizes_)
			t *= s;
		return t;
	}
	size_type dim() const { return N; }

	view begin() { return operator[](0); }
	view end() { return operator[](sizes_[0]); }
	const_view begin() const { return operator[](0); }
	const_view end() const { return operator[](sizes_[0]); }
	const_view cbegin() const { return operator[](0); }
	const_view cend() const { return operator[](sizes_[0]); }

  private:
	T* data_;
	std::array< size_type, N > sizes_;
	size_type subarray_size() const
	{
		size_type s = 1;
		for (size_type i = 1; i < N; ++i)
			s *= sizes_[i];
		return s;
	}
	std::array< size_type, N - 1 > sub_sizes() const
	{
		std::array< size_type, N - 1 > res{};
		for (size_type i = 1; i < N; ++i)
			res[i - 1] = sizes_[i];
		return res;
	}
};

template< typename T >
class NDArrayView< T, 1 >
{
  public:
	template< typename, std::size_t >
	friend class NDArray;
	using value_type = T;
	using size_type = std::size_t;

	NDArrayView(const NDArrayView& other) = default;
	NDArrayView(NDArrayView&& other) noexcept = default;
	NDArrayView& operator=(const NDArrayView& other) = default;
	NDArrayView& operator=(NDArrayView&& other) noexcept = default;
	~NDArrayView() = default;
	NDArrayView(T* data, std::array< size_type, 1 > sizes) : data_(data), sizes_(sizes) {}
	NDArrayView(NDArray< T, 1 >& arr) : data_(arr.data_.get()), sizes_(arr.sizes_) {}
	template< typename It >
	NDArrayView(It begin, It /*end*/, std::array< size_type, 1 > sizes) : data_(&*begin), sizes_(sizes)
	{
	}
	T& operator[](size_type i) { return data_[i]; }
	const T& operator[](size_type i) const { return data_[i]; }
	T& at(size_type i)
	{
		if (i >= sizes_[0])
			throw std::out_of_range("NDArrayView<1>::at: index out of range");
		return data_[i];
	}
	const T& at(size_type i) const
	{
		if (i >= sizes_[0])
			throw std::out_of_range("NDArrayView<1>::at: index out of range");
		return data_[i];
	}
	size_type count() const { return sizes_[0]; }
	size_type total_count() const { return sizes_[0]; }
	size_type dim() const { return 1; }
	T* begin() { return data_; }
	T* end() { return data_ + sizes_[0]; }
	const T* begin() const { return data_; }
	const T* end() const { return data_ + sizes_[0]; }
	const T* cbegin() const { return data_; }
	const T* cend() const { return data_ + sizes_[0]; }

  private:
	T* data_;
	std::array< size_type, 1 > sizes_;
};

template< typename T, std::size_t N >
class NDArrayConstView
{
  public:
	template< typename, std::size_t >
	friend class NDArray;
	using value_type = T;
	using size_type = std::size_t;
	using const_reference = const T&;
	using pointer = const T*;
	using const_view = NDArrayConstView< T, N - 1 >;

	NDArrayConstView(const NDArrayConstView& other) = default;
	NDArrayConstView(NDArrayConstView&& other) noexcept = default;
	NDArrayConstView& operator=(const NDArrayConstView& other) = default;
	NDArrayConstView& operator=(NDArrayConstView&& other) noexcept = default;
	~NDArrayConstView() = default;

	NDArrayConstView(const T* data, std::array< size_type, N > sizes) : data_(data), sizes_(sizes) {}
	NDArrayConstView(const NDArray< T, N >& arr) : data_(arr.data_.get()), sizes_(arr.sizes_) {}
	template< typename It >
	NDArrayConstView(It begin, It /*end*/, std::array< size_type, N > sizes) : data_(&*begin), sizes_(sizes)
	{
	}

	const_view operator[](size_type i) const { return const_view(data_ + i * subarray_size(), sub_sizes()); }
	const_view at(size_type i) const
	{
		if (i >= sizes_[0])
			throw std::out_of_range("NDArrayConstView::at: index out of range");
		return const_view(data_ + i * subarray_size(), sub_sizes());
	}
	size_type count() const { return sizes_[0]; }
	size_type total_count() const
	{
		size_type t = 1;
		for (size_type s : sizes_)
			t *= s;
		return t;
	}
	size_type dim() const { return N; }
	const_view begin() const { return operator[](0); }
	const_view end() const { return operator[](sizes_[0]); }
	const_view cbegin() const { return operator[](0); }
	const_view cend() const { return operator[](sizes_[0]); }

  private:
	const T* data_;
	std::array< size_type, N > sizes_;
	size_type subarray_size() const
	{
		size_type s = 1;
		for (size_type i = 1; i < N; ++i)
			s *= sizes_[i];
		return s;
	}
	std::array< size_type, N - 1 > sub_sizes() const
	{
		std::array< size_type, N - 1 > res{};
		for (size_type i = 1; i < N; ++i)
			res[i - 1] = sizes_[i];
		return res;
	}
};

template< typename T >
class NDArrayConstView< T, 1 >
{
  public:
	template< typename, std::size_t >
	friend class NDArray;
	using value_type = T;
	using size_type = std::size_t;

	NDArrayConstView(const NDArrayConstView& other) = default;
	NDArrayConstView(NDArrayConstView&& other) noexcept = default;
	NDArrayConstView& operator=(const NDArrayConstView& other) = default;
	NDArrayConstView& operator=(NDArrayConstView&& other) noexcept = default;
	~NDArrayConstView() = default;
	NDArrayConstView(const T* data, std::array< size_type, 1 > sizes) : data_(data), sizes_(sizes) {}
	NDArrayConstView(const NDArray< T, 1 >& arr) : data_(arr.data_.get()), sizes_(arr.sizes_) {}
	template< typename It >
	NDArrayConstView(It begin, It /*end*/, std::array< size_type, 1 > sizes) : data_(&*begin), sizes_(sizes)
	{
	}
	const T& operator[](size_type i) const { return data_[i]; }
	const T& at(size_type i) const
	{
		if (i >= sizes_[0])
			throw std::out_of_range("NDArrayConstView<1>::at: index out of range");
		return data_[i];
	}
	size_type count() const { return sizes_[0]; }
	size_type total_count() const { return sizes_[0]; }
	size_type dim() const { return 1; }
	const T* begin() const { return data_; }
	const T* end() const { return data_ + sizes_[0]; }
	const T* cbegin() const { return data_; }
	const T* cend() const { return data_ + sizes_[0]; }

  private:
	const T* data_;
	std::array< size_type, 1 > sizes_;
};
