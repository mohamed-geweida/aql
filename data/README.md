# Datasets

Small, freely licensed datasets used by the examples and tests. Both are plain CSV files: one
header line, then one row of numbers per line, the label in the last column. Load them with
`read_csv("data/iris.csv")`, which gives a `matrix[?, ?]`.

## `iris.csv`: Iris (150 rows, 4 features + label)

- Columns: `sepal_length, sepal_width, petal_length, petal_width` (cm), then `species`
  (0 = setosa, 1 = versicolor, 2 = virginica).
- Source: Fisher, R. (1936). *Iris* [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C56C76
- Licence: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode).
- This copy is the one shipped with scikit-learn (`sklearn/datasets/data/iris.csv`), with its first
  line replaced by column names. UCI notes that this data differs from Fisher's article in two
  samples (the 35th and 38th).

## `digits.csv`: optical recognition of handwritten digits (1797 rows, 64 features + label)

- Columns: `p0 ... p63`, an 8 × 8 image of a handwritten digit (row by row, each pixel 0..16),
  then `digit` (0..9).
- Source: Alpaydin, E. & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits* [Dataset].
  UCI Machine Learning Repository. https://doi.org/10.24432/C50P49
- Licence: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode).
- This copy is the test part of that dataset (1797 of its 5620 images) as shipped with
  scikit-learn (`sklearn/datasets/data/digits.csv.gz`), with a header line added and the numbers
  written as integers.

## `digits_small.csv`: the first 250 rows of `digits.csv`

Same source, licence and columns as `digits.csv` (the header line and its first 250 images, unchanged).
Used by `examples/cnn.aql`, so that the interpreter, which is slow at reading files, runs it quickly.
