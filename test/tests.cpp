#include "../lib/ndarray.hpp"

#include <gtest/gtest.h>

// ========================= NDArray: Конструкторы и базовые операции =========================
TEST(NDArray_Construct, CreateDefault)
{
	NDArray< int, 2 > m(2, 3);
	EXPECT_EQ(m.count(), 2);
	EXPECT_EQ(m.total_count(), 6);
}

TEST(NDArray_Construct, ZeroSize)
{
	NDArray< int, 2 > m(0, 0);
	EXPECT_EQ(m.count(), 0);
	EXPECT_EQ(m.total_count(), 0);
}

TEST(NDArray_Construct, FillValueCtor)
{
	std::array< std::size_t, 2 > sz{ 2, 2 };
	NDArray< int, 2 > m(sz, 7);
	EXPECT_EQ(m(0, 0), 7);
	EXPECT_EQ(m(1, 1), 7);
}

TEST(NDArray_Construct, Copy)
{
	NDArray< int, 2 > m1(2, 2);
	m1(0, 0) = 5;
	NDArray< int, 2 > m2 = m1;
	EXPECT_EQ(m2(0, 0), 5);
}

TEST(NDArray_Construct, CopyTwice)
{
	NDArray< int, 2 > m1(2, 2);
	m1(1, 1) = 5;
	NDArray< int, 2 > m2 = m1;
	NDArray< int, 2 > m3 = m2;
	EXPECT_EQ(m3(1, 1), 5);
}

TEST(NDArray_Construct, MoveTwice)
{
	NDArray< int, 2 > m1(2, 2);
	m1(0, 1) = 7;
	NDArray< int, 2 > m2 = std::move(m1);
	NDArray< int, 2 > m3 = std::move(m2);
	EXPECT_EQ(m3(0, 1), 7);
}

TEST(NDArray_Construct, MoveAssignment)
{
	NDArray< int, 2 > m1(2, 2);
	m1(1, 1) = 77;
	NDArray< int, 2 > m2(2, 2);
	m2 = std::move(m1);
	EXPECT_EQ(m2(1, 1), 77);
}

TEST(NDArray_Construct, SelfAssign)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 0) = 3;
	m = m;
	EXPECT_EQ(m(0, 0), 3);
}

TEST(NDArray_Construct, SelfSwap)
{
	NDArray< int, 2 > m(2, 2);
	m(1, 1) = 8;
	m.swap(m);
	EXPECT_EQ(m(1, 1), 8);
}

TEST(NDArray_Construct, CopyIndependence)
{
	NDArray< int, 2 > m1(2, 2);
	m1(0, 0) = 1;
	NDArray< int, 2 > m2 = m1;
	m1(0, 0) = 9;
	EXPECT_EQ(m2(0, 0), 1);
}

TEST(NDArray_Construct, SingleElement)
{
	NDArray< int, 2 > m(1, 1);
	m(0, 0) = 123;
	EXPECT_EQ(m(0, 0), 123);
}

TEST(NDArray_Construct, OneRowManyCols)
{
	NDArray< int, 2 > m(1, 4);
	m(0, 2) = 55;
	EXPECT_EQ(m(0, 2), 55);
}

TEST(NDArray_Construct, OneCol)
{
	NDArray< int, 2 > m(3, 1);
	m(2, 0) = 99;
	EXPECT_EQ(m(2, 0), 99);
}

TEST(NDArray_Construct, FourByOne)
{
	NDArray< int, 2 > m(4, 1);
	m(3, 0) = 77;
	EXPECT_EQ(m(3, 0), 77);
}

TEST(NDArray_Construct, OneByFour)
{
	NDArray< int, 2 > m(1, 4);
	m(0, 3) = 66;
	EXPECT_EQ(m(0, 3), 66);
}

TEST(NDArray_Construct, FiveByTwo)
{
	NDArray< int, 2 > m(5, 2);
	m(4, 1) = 55;
	EXPECT_EQ(m(4, 1), 55);
}

TEST(NDArray_Construct, TwoByFive)
{
	NDArray< int, 2 > m(2, 5);
	m(1, 4) = 44;
	EXPECT_EQ(m(1, 4), 44);
}

TEST(NDArray_Construct, TenByOne)
{
	NDArray< int, 2 > m(10, 1);
	m(9, 0) = 1234;
	EXPECT_EQ(m(9, 0), 1234);
}

TEST(NDArray_Construct, OneByTen)
{
	NDArray< int, 2 > m(1, 10);
	m(0, 9) = 4321;
	EXPECT_EQ(m(0, 9), 4321);
}

TEST(NDArray_Construct, ThreeByThree)
{
	NDArray< int, 2 > m(3, 3);
	m(2, 2) = 99;
	EXPECT_EQ(m(2, 2), 99);
}

TEST(NDArray_Construct, ThreeByTwoFormula)
{
	NDArray< int, 2 > m(3, 2);
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 2; ++j)
			m(i, j) = i * 10 + j;
	EXPECT_EQ(m(2, 1), 21);
}

TEST(NDArray_Construct, TwoByThreeFormula)
{
	NDArray< int, 2 > m(2, 3);
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 3; ++j)
			m(i, j) = i * 100 + j;
	EXPECT_EQ(m(1, 2), 102);
}

TEST(NDArray_Construct, AllDifferent)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 0) = 1;
	m(0, 1) = 2;
	m(1, 0) = 3;
	m(1, 1) = 4;
	EXPECT_EQ(m(0, 0), 1);
	EXPECT_EQ(m(0, 1), 2);
	EXPECT_EQ(m(1, 0), 3);
	EXPECT_EQ(m(1, 1), 4);
}

TEST(NDArray_Construct, LargeValues)
{
	NDArray< int, 2 > m(2, 2);
	m(1, 0) = 1000000;
	EXPECT_EQ(m(1, 0), 1000000);
}

TEST(NDArray_Construct, NegativeValues)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 1) = -5;
	EXPECT_EQ(m(0, 1), -5);
}

TEST(NDArray_Construct, ZeroValue)
{
	NDArray< int, 2 > m(2, 2);
	m(1, 1) = 0;
	EXPECT_EQ(m(1, 1), 0);
}

TEST(NDArray_Construct, DifferentRows)
{
	NDArray< int, 2 > m(3, 2);
	m(0, 1) = 1;
	m(1, 1) = 2;
	m(2, 1) = 3;
	EXPECT_EQ(m(1, 1), 2);
}

TEST(NDArray_Construct, DifferentCols)
{
	NDArray< int, 2 > m(2, 3);
	m(0, 0) = 4;
	m(0, 1) = 5;
	m(0, 2) = 6;
	EXPECT_EQ(m(0, 2), 6);
}

TEST(NDArray_Construct, LargeArrayFill)
{
	NDArray< int, 2 > m(100, 100);
	for (int i = 0; i < 100; ++i)
		for (int j = 0; j < 100; ++j)
			m(i, j) = i * 100 + j;
	EXPECT_EQ(m(99, 99), 9999);
	EXPECT_EQ(m(0, 0), 0);
	EXPECT_EQ(m(50, 50), 5050);
}

// ========================= NDArray: Доступ к элементам =========================
TEST(NDArray_Access, FillAndAccess)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 0) = 1;
	m(0, 1) = 2;
	m(1, 0) = 3;
	m(1, 1) = 4;
	EXPECT_EQ(m(1, 0), 3);
}

TEST(NDArray_Access, AtAccess)
{
	NDArray< int, 2 > m(2, 2);
	m(1, 0) = 11;
	EXPECT_EQ(m.at(1, 0), 11);
}

TEST(NDArray_Access, ConstAccess)
{
	NDArray< int, 2 > m(2, 2);
	m(1, 1) = 42;
	const NDArray< int, 2 >& cm = m;
	EXPECT_EQ(cm(1, 1), 42);
}

TEST(NDArray_Access, DifferentValues)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 0) = 10;
	m(0, 1) = 20;
	m(1, 0) = 30;
	m(1, 1) = 40;
	EXPECT_EQ(m(0, 1), 20);
	EXPECT_EQ(m(1, 0), 30);
}

TEST(NDArray_Access, AssignAgain)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 0) = 1;
	m(0, 0) = 5;
	EXPECT_EQ(m(0, 0), 5);
}

// ========================= NDArray: Сравнение и swap =========================
TEST(NDArray_Compare, Compare)
{
	NDArray< int, 2 > a(2, 2), b(2, 2);
	a(0, 0) = 1;
	b(0, 0) = 1;
	EXPECT_TRUE(a.is_equal(b));
}

TEST(NDArray_Compare, Swap)
{
	NDArray< int, 2 > a(2, 2), b(2, 2);
	a(0, 0) = 1;
	b(0, 0) = 2;
	a.swap(b);
	EXPECT_EQ(a(0, 0), 2);
	EXPECT_EQ(b(0, 0), 1);
}

TEST(NDArray_Compare, SwapDifferentValues)
{
	NDArray< int, 2 > a(2, 2), b(2, 2);
	a(0, 0) = 1;
	a(1, 1) = 2;
	b(0, 0) = 3;
	b(1, 1) = 4;
	a.swap(b);
	EXPECT_EQ(a(0, 0), 3);
	EXPECT_EQ(a(1, 1), 4);
	EXPECT_EQ(b(0, 0), 1);
	EXPECT_EQ(b(1, 1), 2);
}

TEST(NDArray_Compare, CopyAndChange)
{
	NDArray< int, 2 > m1(2, 2);
	m1(0, 0) = 5;
	NDArray< int, 2 > m2 = m1;
	m2(0, 0) = 10;
	EXPECT_EQ(m1(0, 0), 5);
	EXPECT_EQ(m2(0, 0), 10);
}

TEST(NDArray_Compare, MoveAndChange)
{
	NDArray< int, 2 > m1(2, 2);
	m1(1, 1) = 7;
	NDArray< int, 2 > m2 = std::move(m1);
	m2(1, 1) = 8;
	EXPECT_EQ(m2(1, 1), 8);
}

// ========================= NDArray: Исключения и граничные случаи =========================
TEST(NDArray_Exception, AtOutOfRange)
{
	NDArray< int, 2 > m(2, 2);
	EXPECT_THROW(m.at(2, 0), std::out_of_range);
	EXPECT_THROW(m.at(0, 2), std::out_of_range);
}

// ========================= NDArrayView =========================
TEST(NDArrayView, BasicAccess)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 1) = 42;
	NDArrayView< int, 2 > v(m);
	EXPECT_EQ(v[0][1], 42);
}

TEST(NDArrayView, ModifyThroughView)
{
	NDArray< int, 2 > m(2, 2);
	NDArrayView< int, 2 > v(m);
	v[1][0] = 99;
	EXPECT_EQ(m(1, 0), 99);
}

TEST(NDArrayView, ViewCount)
{
	NDArray< int, 2 > m(3, 2);
	NDArrayView< int, 2 > v(m);
	EXPECT_EQ(v.count(), 3);
}

TEST(NDArrayView, ViewTotalCount)
{
	NDArray< int, 2 > m(3, 2);
	NDArrayView< int, 2 > v(m);
	EXPECT_EQ(v.total_count(), 6);
}

TEST(NDArrayView, ViewDim)
{
	NDArray< int, 2 > m(3, 2);
	NDArrayView< int, 2 > v(m);
	EXPECT_EQ(v.dim(), 2);
}

// ========================= NDArrayConstView =========================
TEST(NDArrayConstView, BasicAccess)
{
	NDArray< int, 2 > m(2, 2);
	m(1, 1) = 77;
	NDArrayConstView< int, 2 > v(m);
	EXPECT_EQ(v[1][1], 77);
}

TEST(NDArrayConstView, ConstViewCount)
{
	NDArray< int, 2 > m(4, 1);
	NDArrayConstView< int, 2 > v(m);
	EXPECT_EQ(v.count(), 4);
}

TEST(NDArrayConstView, ConstViewTotalCount)
{
	NDArray< int, 2 > m(2, 5);
	NDArrayConstView< int, 2 > v(m);
	EXPECT_EQ(v.total_count(), 10);
}

TEST(NDArrayConstView, ConstViewDim)
{
	NDArray< int, 2 > m(2, 5);
	NDArrayConstView< int, 2 > v(m);
	EXPECT_EQ(v.dim(), 2);
}

TEST(NDArrayConstView, AccessViaConstView)
{
	NDArray< int, 2 > m(2, 2);
	m(0, 1) = 123;
	const NDArray< int, 2 >& cm = m;
	auto v = NDArrayConstView< int, 2 >(cm);
	EXPECT_EQ(v[0][1], 123);
}

int main(int argc, char** argv)
{
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
