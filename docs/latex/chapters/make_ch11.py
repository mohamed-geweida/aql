r"""Writes 11_examples.tex (same layout for every example). Run: python make_ch11.py"""
ex = [
 ("hello", r"Smallest program: text and numbers.", r"Printing, \code{/} and \code{//} and \code{\%}."),
 ("phases", r"The textbook example \code{position = initial + rate * 60}.", r"Constant folding: the optimizer replaces the computation by \code{160.0}."),
 ("fact", r"Recursion, \code{else if}, \code{while}, \code{for}.", r"Specialization, definite assignment, short-circuit \code{and}."),
 ("vectors", r"Vectors, matrices, slicing, pipeline.", r"\code{@}, \code{.T}, indexing, slice assignment, \code{|>}."),
 ("linreg", r"Linear regression $y = 2x_1 + 3x_2 + 1$ by gradient descent.", r"\code{model}, \code{train}, \code{predict}, \code{m.w}, \code{m.b}."),
 ("iris", r"A real dataset with sizes known at run time.", r"\code{read\_csv}, \code{matrix[?,4]}, \code{rows}, \code{cols}, \code{shuffle}, \code{mse}, \code{log}."),
 ("classify", r"Four classifiers and k-means on Iris.", r"\code{softmax}, \code{knn}, \code{naive\_bayes}, \code{tree}, \code{kmeans}, \code{accuracy}."),
 ("network", r"A dense neural network on Iris, and XOR.", r"\code{network(input, dense, tanh, softmax)}, \code{batch}, \code{optimizer adam}."),
 ("cnn", r"A small convolutional network on handwritten digits.", r"\code{input(8,8,1)}, \code{conv}, \code{maxpool}, \code{flatten}."),
]
out = [r"\chapter{The example programs}\label{ch:examples}",
r"""The \code{examples/} folder holds nine programs. They are used three ways: to learn the language, as inputs of the test suite, and in the demo.
For each one this chapter shows the source, the exact command lines, and the output. \textbf{The output of \code{aql run} (interpreter) and of the \code{.exe} was captured separately and compared by the script that generated this document}; the files shown here are the \code{.exe} output, and they equal the interpreter's output (and \code{tests/golden/NAME.out}).""",
r"""\note{Run every command from the project folder. The \code{build} folder must exist (the bootstrap script creates it). Paths such as \code{data/iris.csv} inside programs are relative to the folder you run from.}"""]
for n, what, feat in ex:
    out.append(r"\section{\texttt{%s.aql}}" % n)
    out.append(r"\textbf{What it shows.} %s \textbf{Features:} %s" % (what, feat))
    out.append(r"\aqlfile{examples/%s.aql}" % n)
    out.append("\\begin{ps}\n"
               "python aql.py run examples\\%s.aql          # interpreter\n"
               "build\\aqlc.exe build examples\\%s.aql      # makes build\\%s.exe\n"
               "build\\%s.exe                                # native\n\\end{ps}" % (n, n, n, n))
    out.append(r"\outfile{exe_%s.txt}" % n)
out.append(r"""\section{Checking that interpreter and \texttt{.exe} agree}
To compare for yourself on any example (use \code{cmd /c} for the redirections and \code{fc.exe}: in PowerShell, \code{>} changes the file encoding and \code{fc} is an alias of \code{Format-Custom}, not the file-compare tool):
\begin{ps}
cmd /c "python aql.py run examples\iris.aql > build\a.txt"
build\aqlc.exe build examples\iris.aql
cmd /c "build\iris.exe > build\b.txt"
fc.exe build\a.txt build\b.txt
\end{ps}
\code{fc.exe} reports ``no differences encountered''. The automated version of this check is \code{tests/test\_both\_modes.py}
(Chapter~\ref{ch:tests}).

\section{The programs in \texttt{tests/programs/}}
Four more programs exercise the self-hosting features. They are test inputs, not tutorials, but they show the language features of Phases 8 and 9f well.
\subsection{\texttt{lists.aql}}
\aqlfile{tests/programs/lists.aql}
\begin{ps}
python aql.py run tests\programs\lists.aql
\end{ps}
\outfile{prog_lists.txt}
\subsection{\texttt{records.aql}}
\aqlfile{tests/programs/records.aql}
\outfile{prog_records.txt}
\subsection{\texttt{fusion.aql}}
Element-wise chains that become one loop each; the last line \emph{fails on purpose} (exit code 1) to test the run-time shape check. Long lines are cut in the listing.
\aqlfile{tests/programs/fusion.aql}
\outfile{prog_fusion.txt}
\subsection{\texttt{io.aql}}
Needs the \code{build} folder; run it from the project folder. It also fails on purpose at the end (reading a missing file).
\aqlfile{tests/programs/io.aql}
\begin{ps}
python aql.py run tests\programs\io.aql first second
\end{ps}
\outfile{prog_io.txt}
""")
open("11_examples.tex", "w", encoding="utf-8").write("\n\n".join(out) + "\n")
