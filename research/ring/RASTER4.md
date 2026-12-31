# Raster4 instruction reference

Raster4 runs straight-line programs over a two-dimensional numeric field. Its [reference interpreter](raster.py) needs Python and NumPy. The program is a byte string. The decoder reads the high nibble first, then the low nibble. Each instruction and each numeric operand takes four bits. A matrix literal also carries inline bits.

## State

The stack initially holds the input as a float64 field with one channel, in height, width, channel order. Coordinates start at the upper left with x increasing to the right and y increasing downwards. They are independent of the stack. M(a) denotes the mean of a weighted by the absolute values of the original input. For all-zero input M(a) is zero. The final result is the top of the stack.

| Hex | Name | Effect |
|---|---|---|
| 0 | NOP | No change. Also used to finish a byte. |
| 1 | DUP | Copy the top stack entry. |
| 2 | ADD | Replace a, b with a + b using NumPy broadcasting. |
| 3 | SUB | Replace a, b with a − b. |
| 4 | MUL | Replace a, b with their elementwise product. |
| 5 | CENTER | Subtract M(x) from x and M(y) from y. |
| 6 t | SHEAR | Subtract y × (t / 8) × M(xy) / M(y²) from x. Skip when M(y²) is zero. |
| 7 p | RMS | Divide each coordinate u by sqrt(M(u²)) + p / 8. Replace a zero divisor with one. |
| 8 r | RING | Gather the 4r integer offsets with Manhattan distance r > 0. Start at (r, 0), move clockwise, append the sample axis last. Use zero outside the field. |
| 9 k | MODE | Reduce the last axis of length n to the sum of a[j] × exp(2πi jk / n) for j from 0 to n − 1. Require k < n. |
| A w h u v b | SPLAT | Sum a field at a grid of w columns and h rows with the weights below. Return one row per site, x varying fastest. |
| B j | DELETE | Remove index j along the first axis, counting from zero in the current array. |
| C | PLANES | Flatten in row-major order. For complex input concatenate the real and imaginary planes in that order. |
| D m | BITS | Push a matrix with m rows and as many columns as the number of elements in the current top entry. Read one bit per cell in row-major order, most significant bit first. Pad the literal with zeros to a nibble boundary. |
| E | DOT | Replace a, b with the matrix product b @ a. |
| F | MAXINDEX | Replace the top with the first flat index of its maximum, counting from zero. |

For SPLAT, the transformed pixel coordinates in grid units are X = xu / 4 + (w − 1) / 2 and Y = yv / 4 + (h − 1) / 2. Site (i, j) receives the field value times exp(−b × ((X − i)² + (Y − j)²) / 4). Both grid dimensions must be positive. Grid values are sums without further normalization.

## Short examples

- `14` squares a field pointwise. `13` returns a field of zeros.
- `a11000c0` sums all values into a one-element vector.
- `cd3842ef` accepts a 2 × 2 array, flattens it and selects the largest of the first three elements. The literal consists of the rows 1000, 0100 and 0010. For input [[1, 7], [4, 9]] the result is 1.

[Offline tests](test_ring.py) cover the examples, offset ordering, padding, malformed operands, binary assembly, rectangular fields and the independent implementation.

## Ring46 disassembly

```text
5 67 74               CENTER   SHEAR 7   RMS 4
1 82 92 4             DUP   RING 2   MODE 2   MUL
a35466                SPLAT 3 5 4 6 6
be b7 c               DELETE 14   DELETE 7   PLANES
da                    BITS 10
586d66250d2c4d26ba176e7c380bc4161be70e82d68a47e29a90eb0991bae54d0
e f 0                 DOT   MAXINDEX   NOP
```

The two deleted sites use descending indices so that both refer to the original grid. Thirteen complex sites yield 26 real numbers. The 65 hex digits of the literal hold all 260 weights without row padding. The other 27 nibbles include a final NOP. Together they occupy 46 bytes.

For the eight samples E, SE, S, SW, W, NW, N, NE the mode uses the factors 1, i, −1, −i repeated twice. Its real part is E + W − S − N and its imaginary part is SE + NW − SW − NE. This identity lets the [independent verifier](model.py) use direct sums in place of an FFT.
