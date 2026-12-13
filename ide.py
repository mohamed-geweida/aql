"""Aql IDE (SPEC §9): editor, errors, run/build and one tab per compiler phase. Standard library only.

    python ide.py [file.aql]

The phase tabs call the Python compiler directly. Run and Build start `aql.py` as a separate
process, so a looping program can be stopped.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import aql
from aqlc import grammar, slr_generator, symtab_views
from aqlc.ast_nodes import build_ast, format_ast
from aqlc.codegen_x64 import build_exe
from aqlc.ir import format_tac, generate, load_runtime
from aqlc.ll1_parser import Node, parse
from aqlc.optimize import optimize
from aqlc.semantic import Analyzer
from aqlc.sources import load_program

ROOT = os.path.dirname(os.path.abspath(__file__))
FONT = ("Consolas", 11)
ORGANIZATIONS = ["Unordered list", "Ordered list", "Hash table", "Binary search tree"]
COLUMNS = [("name", "Name", 110), ("address", "Address", 70), ("type", "Type", 110), ("dims", "Dimensions", 100),
           ("declared", "Declared (line)", 100), ("used", "Referenced (lines)", 160), ("where", "Position", 150)]
MAX_DRAWN = 1500          # nodes in one diagram
MAX_OUTPUT = 200_000      # characters of program output shown
GRAMMAR_VIEWS = ["Grammar", "FIRST / FOLLOW", "LL(1) table", "LL(1) parse trace", "SLR(1)"]


def scrolled(parent: tk.Widget, widget_class: type, **options) -> tuple[ttk.Frame, tk.Widget]:
    """A widget with both scrollbars, inside a frame."""
    frame = ttk.Frame(parent)
    widget = widget_class(frame, **options)
    vertical = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
    horizontal = ttk.Scrollbar(frame, orient="horizontal", command=widget.xview)
    widget.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    widget.grid(row=0, column=0, sticky="nsew")
    vertical.grid(row=0, column=1, sticky="ns")
    horizontal.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, widget


def set_text(widget: tk.Text, content: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", content)
    widget.configure(state="disabled")


def box_width(label: str) -> int:
    return max(len(line) for line in label.split("\n")) * 7 + 12


def draw_tree(canvas: tk.Canvas, nodes: list[tuple[str, float, int, int]]) -> None:
    """Draw boxes and lines. nodes: (label, x of the centre, depth, index of the parent or -1)."""
    canvas.delete("all")
    if not nodes:
        return
    points = [(x + 10, 30 + depth * 60) for _, x, depth, _ in nodes]
    for (x, y), (_, _, _, parent) in zip(points, nodes):
        if parent >= 0:
            px, py = points[parent]
            canvas.create_line(px, py + 17, x, y - 17, fill="#888888")
    for (x, y), (label, _, _, _) in zip(points, nodes):
        half = box_width(label) / 2
        canvas.create_rectangle(x - half, y - 17, x + half, y + 17, fill="#eef4ff", outline="#4a6fa5")
        canvas.create_text(x, y, text=label, font=("Consolas", 9), justify="center")
    canvas.configure(scrollregion=canvas.bbox("all"))
    left, _, right, _ = canvas.bbox("all")
    canvas.update_idletasks()
    canvas.xview_moveto(max(0.0, (points[0][0] - left - canvas.winfo_width() / 2) / (right - left)))
    canvas.yview_moveto(0)


def node_label(node: Node) -> str:
    if node.token is not None and node.token.lexeme != node.symbol:
        return f"{node.symbol} '{node.token.lexeme}'"
    return node.symbol


def layout_parse_tree(root: Node) -> list[tuple[str, float, int, int]]:
    """Each subtree gets a strip as wide as its boxes need; a parent is centred over its strip."""
    widths: dict[int, int] = {}

    def label(node: Node) -> str:
        return node_label(node).replace(" '", "\n'", 1)

    def measure(node: Node) -> int:
        below = sum(measure(child) for child in node.children)
        widths[id(node)] = max(box_width(label(node)) + 8, below)
        return widths[id(node)]

    nodes: list[tuple[str, float, int, int]] = []

    def place(node: Node, left: float, depth: int, parent: int) -> None:
        index = len(nodes)
        nodes.append((label(node), left + widths[id(node)] / 2, depth, parent))
        left += (widths[id(node)] - sum(widths[id(child)] for child in node.children)) / 2
        for child in node.children:
            place(child, left, depth + 1, index)
            left += widths[id(child)]

    measure(root)
    place(root, 0, 0, -1)
    return nodes


def layout_search_tree(root: symtab_views.TreeNode | None) -> list[tuple[str, float, int, int]]:
    """x = position in A-Z order, so a left child is drawn left and a right child right."""
    nodes: list[list] = []
    right_edge = [0]

    def place(node: symtab_views.TreeNode, depth: int, parent: int) -> None:
        index = len(nodes)
        nodes.append([node.sym.name, 0, depth, parent])
        if node.left:
            place(node.left, depth + 1, index)
        width = box_width(node.sym.name) + 16
        nodes[index][1] = right_edge[0] + width / 2
        right_edge[0] += width
        if node.right:
            place(node.right, depth + 1, index)

    if root:
        place(root, 0, -1)
    return [tuple(n) for n in nodes]


class Ide:
    def __init__(self, window: tk.Tk) -> None:
        self.window = window
        self.path: str | None = None
        self.newline = "\n"
        self.process: subprocess.Popen | None = None
        self.tree: Node | None = None
        self.tree_items: dict[str, Node] = {}
        self.scopes: list = []
        self.references: dict = {}
        self.smap = None
        self.tables: tuple = ()
        self.tac = None
        self.trace: list[str] = []
        self.error_places: list[tuple[int, int] | None] = []
        self.temp_name = f".aqlide_{os.getpid()}.aql"
        self.run_name = f".aqlide_{os.getpid()}_run.aql"     # Analyze must not touch a running program's file

        window.geometry("1400x850")
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.build_toolbar()
        vertical = ttk.PanedWindow(window, orient="vertical")
        vertical.pack(fill="both", expand=True)
        top = ttk.PanedWindow(vertical, orient="horizontal")
        vertical.add(top, weight=3)
        top.add(self.build_editor(top), weight=2)
        top.add(self.build_phases(top), weight=3)
        vertical.add(self.build_bottom(vertical), weight=1)
        self.show_grammar()
        self.set_title()
        for key, action in (("<Control-o>", self.open), ("<Control-s>", self.save),
                            ("<F5>", self.run), ("<F6>", self.analyze)):
            window.bind(key, lambda event, a=action: (a(), "break")[1])
        self.editor.bind("<Control-o>", lambda event: (self.open(), "break")[1])   # Text's own Ctrl+O adds a line

    # ---- building the window ---------------------------------------------------------------

    def build_toolbar(self) -> None:
        bar = ttk.Frame(self.window, padding=4)
        bar.pack(fill="x")
        for label, action in (("New", self.new), ("Open (Ctrl+O)", self.open), ("Save (Ctrl+S)", self.save),
                              ("Analyze (F6)", self.analyze), ("Run (F5)", self.run), ("Stop", self.stop),
                              ("Build .exe", self.build)):
            ttk.Button(bar, text=label, command=action).pack(side="left", padx=2)
        ttk.Label(bar, text="  Optimization:").pack(side="left")
        self.level = ttk.Combobox(bar, values=["-O0", "-O1", "-Ofast"], width=7, state="readonly")
        self.level.set("-O1")
        self.level.pack(side="left")
        self.status = ttk.Label(bar, text="")
        self.status.pack(side="right", padx=8)

    def build_editor(self, parent: tk.Widget) -> ttk.Frame:
        frame = ttk.Frame(parent)
        self.gutter = tk.Canvas(frame, width=44, bg="#f0f0f0", highlightthickness=0)
        self.editor = tk.Text(frame, font=FONT, wrap="none", undo=True, width=50)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.editor.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=self.editor.xview)

        def scrolled_to(first: str, last: str) -> None:
            vertical.set(first, last)
            self.window.after_idle(self.draw_line_numbers)

        self.editor.configure(yscrollcommand=scrolled_to, xscrollcommand=horizontal.set)
        self.gutter.grid(row=0, column=0, sticky="ns")
        self.editor.grid(row=0, column=1, sticky="nsew")
        vertical.grid(row=0, column=2, sticky="ns")
        horizontal.grid(row=1, column=1, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        self.editor.tag_configure("error", background="#ffd9d9")
        self.editor.bind("<KeyRelease>", lambda event: self.draw_line_numbers())
        self.editor.bind("<Configure>", lambda event: self.draw_line_numbers())
        self.editor.bind("<<Modified>>", lambda event: self.set_title())
        return frame

    def build_phases(self, parent: tk.Widget) -> ttk.Notebook:
        self.phases = ttk.Notebook(parent)

        self.tokens = ttk.Treeview(self.phases, columns=("place", "kind", "lexeme"), show="headings")
        for column, title in (("place", "line:col"), ("kind", "kind"), ("lexeme", "lexeme")):
            self.tokens.heading(column, text=title)
        self.phases.add(self.tokens, text="Tokens")

        page = ttk.Frame(self.phases)
        self.grammar_view = ttk.Combobox(page, values=GRAMMAR_VIEWS, state="readonly")
        self.grammar_view.set(GRAMMAR_VIEWS[0])
        self.grammar_view.pack(fill="x")
        self.grammar_view.bind("<<ComboboxSelected>>", lambda event: self.show_grammar())
        frame, self.grammar_text = scrolled(page, tk.Text, font=FONT, wrap="none")
        frame.pack(fill="both", expand=True)
        self.phases.add(page, text="Grammar")

        parse_pages = ttk.Notebook(self.phases)
        frame, self.outline = scrolled(parse_pages, ttk.Treeview, show="tree")
        parse_pages.add(frame, text="Outline")
        page = ttk.Frame(parse_pages)
        ttk.Label(page, text="Drag to move. Click a node in the Outline to draw only that part.").pack(anchor="w")
        frame, self.diagram = scrolled(page, tk.Canvas, bg="white")
        frame.pack(fill="both", expand=True)
        parse_pages.add(page, text="Diagram")
        self.draggable(self.diagram)
        self.outline.bind("<<TreeviewSelect>>", lambda event: self.draw_selected())
        self.phases.add(parse_pages, text="Parse tree")

        frame, self.ast_text = scrolled(self.phases, tk.Text, font=FONT, wrap="none")
        self.phases.add(frame, text="AST")
        self.phases.add(self.build_symbols(self.phases), text="Symbol tables")
        frame, self.tac_text = scrolled(self.phases, tk.Text, font=FONT, wrap="none")
        self.phases.add(frame, text="TAC")
        frame, self.asm_text = scrolled(self.phases, tk.Text, font=FONT, wrap="none")
        self.asm_page = frame
        self.phases.add(frame, text="Assembly")
        self.phases.bind("<<NotebookTabChanged>>", lambda event: self.show_assembly())
        return self.phases

    def build_symbols(self, parent: tk.Widget) -> ttk.Frame:
        page = ttk.Frame(parent)
        bar = ttk.Frame(page, padding=4)
        bar.pack(fill="x")
        ttk.Label(bar, text="Scope:").pack(side="left")
        self.scope_box = ttk.Combobox(bar, state="readonly", width=28)
        self.scope_box.pack(side="left", padx=4)
        self.scope_box.bind("<<ComboboxSelected>>", lambda event: self.show_scope())
        ttk.Label(bar, text="Look up:").pack(side="left", padx=(12, 0))
        self.lookup_box = ttk.Combobox(bar, width=16)
        self.lookup_box.pack(side="left", padx=4)
        self.lookup_box.bind("<<ComboboxSelected>>", lambda event: self.look_up())
        self.lookup_box.bind("<Return>", lambda event: self.look_up())
        ttk.Button(bar, text="Find", command=self.look_up).pack(side="left")
        self.lookup_result = ttk.Label(page, text="", font=FONT, padding=4)
        self.lookup_result.pack(fill="x")

        views = ttk.Notebook(page)
        views.pack(fill="both", expand=True)
        sheet = ttk.Frame(views)
        views.add(sheet, text="Table")
        pick = ttk.Frame(sheet, padding=4)
        pick.pack(fill="x")
        ttk.Label(pick, text="Organization:").pack(side="left")
        self.organization = ttk.Combobox(pick, values=ORGANIZATIONS, state="readonly", width=20)
        self.organization.set(ORGANIZATIONS[0])
        self.organization.pack(side="left", padx=4)
        self.organization.bind("<<ComboboxSelected>>", lambda event: self.show_sheet())
        frame, self.sheet = scrolled(sheet, ttk.Treeview, columns=[c[0] for c in COLUMNS], show="headings")
        frame.pack(fill="both", expand=True)
        for column, title, width in COLUMNS:
            self.sheet.heading(column, text=title)
            self.sheet.column(column, width=width, minwidth=width, stretch=False)
        grid = ttk.Frame(views)
        views.add(grid, text="Four structures")
        titles = ["Unordered list (linear search)", "Ordered list (binary search)",
                  "Hash table (chaining)", "Binary search tree"]
        self.table_views: list[tk.Widget] = []
        for i, title in enumerate(titles):
            box = ttk.LabelFrame(grid, text=title)
            box.grid(row=i // 2, column=i % 2, sticky="nsew", padx=2, pady=2)
            if i < 3:
                frame, view = scrolled(box, tk.Text, font=("Consolas", 10), wrap="none", width=30, height=8)
            else:
                frame, view = scrolled(box, tk.Canvas, bg="white", width=200, height=160)
                self.draggable(view)
            frame.pack(fill="both", expand=True)
            self.table_views.append(view)
        for i in (0, 1):
            grid.rowconfigure(i, weight=1, uniform="row")
            grid.columnconfigure(i, weight=1, uniform="column")
        return page

    def build_bottom(self, parent: tk.Widget) -> ttk.Notebook:
        self.bottom = ttk.Notebook(parent)
        frame, self.errors = scrolled(self.bottom, tk.Listbox, font=FONT, height=8)
        self.bottom.add(frame, text="Errors")
        self.errors.bind("<<ListboxSelect>>", lambda event: self.jump_to_error())
        frame, self.output = scrolled(self.bottom, tk.Text, font=FONT, height=8, wrap="none")
        self.bottom.add(frame, text="Output")
        return self.bottom

    def draggable(self, canvas: tk.Canvas) -> None:
        canvas.bind("<ButtonPress-1>", lambda e: canvas.scan_mark(e.x, e.y))
        canvas.bind("<B1-Motion>", lambda e: canvas.scan_dragto(e.x, e.y, gain=1))
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-e.delta // 120, "units"))
        canvas.bind("<Shift-MouseWheel>", lambda e: canvas.xview_scroll(-e.delta // 120, "units"))

    # ---- files -----------------------------------------------------------------------------

    def set_title(self) -> None:
        star = " *" if self.editor.edit_modified() else ""
        self.window.title(f"Aql IDE - {self.path or 'untitled'}{star}")

    def draw_line_numbers(self) -> None:
        self.gutter.delete("all")
        index = self.editor.index("@0,0")
        while True:
            info = self.editor.dlineinfo(index)
            if info is None:
                break
            self.gutter.create_text(40, info[1], anchor="ne", text=index.split(".")[0], font=FONT, fill="#777777")
            index = self.editor.index(f"{index}+1line")

    def discard_ok(self) -> bool:
        """Ask before throwing away unsaved changes."""
        if not self.editor.edit_modified():
            return True
        answer = messagebox.askyesnocancel("Unsaved changes", "Save the changes first?")
        if answer is None:
            return False
        return self.save() if answer else True

    def load(self, path: str | None, text: str) -> None:
        self.path = path
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", text)
        self.editor.edit_reset()
        self.editor.edit_modified(False)
        self.set_title()
        self.window.after_idle(self.draw_line_numbers)

    def new(self) -> None:
        if self.discard_ok():
            self.load(None, "")

    def open(self, path: str | None = None) -> None:
        if not self.discard_ok():
            return
        path = path or filedialog.askopenfilename(initialdir=os.path.join(ROOT, "examples"),
                                                  filetypes=[("Aql programs", "*.aql"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8", newline="") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError) as problem:
            messagebox.showerror("Cannot open", str(problem))
            return
        self.newline = "\r\n" if "\r\n" in text else "\n"
        self.load(os.path.abspath(path), text.replace("\r\n", "\n"))
        self.analyze()

    def write(self, path: str) -> bool:
        try:
            with open(path, "w", encoding="utf-8", newline=self.newline) as fh:
                fh.write(self.editor.get("1.0", "end-1c"))
        except OSError as problem:
            messagebox.showerror("Cannot save", str(problem))
            return False
        return True

    def save(self) -> bool:
        path = self.path or filedialog.asksaveasfilename(initialdir=ROOT, defaultextension=".aql",
                                                         filetypes=[("Aql programs", "*.aql")])
        if not path or not self.write(path):
            return False
        self.path = os.path.abspath(path)
        self.editor.edit_modified(False)
        self.set_title()
        return True

    def source_file(self, temp_name: str = "") -> str | None:
        """The file to compile: the saved one, or a temporary copy next to it (so imports still work)."""
        if self.path and not self.editor.edit_modified():
            return self.path
        temp = os.path.join(os.path.dirname(self.path) if self.path else ROOT, temp_name or self.temp_name)
        return temp if self.write(temp) else None

    def remove_temp(self, path: str) -> None:
        if os.path.basename(path).startswith(".aqlide_") and os.path.exists(path):
            os.remove(path)

    def shown_name(self, text: str) -> str:
        return text.replace(self.run_name, self.temp_name).replace(self.temp_name, os.path.basename(self.path) if self.path else "untitled.aql")

    def close(self) -> None:
        if self.discard_ok():
            self.stop()
            self.remove_temp(os.path.join(os.path.dirname(self.path) if self.path else ROOT, self.run_name))
            self.window.destroy()

    # ---- compiling -------------------------------------------------------------------------

    def analyze(self) -> bool:
        """Run every front-end phase on the editor text and fill the tabs. True if there are no errors."""
        path = self.source_file()
        if path is None:
            return False
        self.tree, self.tac, self.scopes, self.trace = None, None, [], []
        self.references = {}
        smap, errors, tokens = None, [], []
        program_ast = ""
        crash = ""
        try:
            tokens, errors, smap = load_program(path)
            self.tree, syntax_errors = parse(tokens, self.trace)
            errors += syntax_errors
            if not errors:
                program, errors = build_ast(self.tree)
                program_ast = format_ast(program)
                self.references = symtab_views.references(program)
                if not errors:
                    analyzer = Analyzer(program, load_runtime(), smap.where)
                    result = analyzer.run()
                    errors = result.warnings + result.errors
                    self.scopes = result.scopes
                    if not result.errors:
                        self.tac = generate(program, analyzer, smap.real_line)
                        if self.level.get() != "-O0":
                            optimize(self.tac)
        except Exception as problem:          # a compiler crash must not take the editor down
            crash = f"internal compiler error: {type(problem).__name__}: {problem}"
        finally:
            self.remove_temp(path)

        self.smap = smap
        self.show_tokens(tokens, smap)
        self.show_parse_tree()
        set_text(self.ast_text, program_ast or "No AST: fix the errors first.")
        set_text(self.tac_text, format_tac(self.tac) if self.tac else "No three-address code: fix the errors first.")
        set_text(self.asm_text, "")
        self.scope_box.configure(values=[s.name for s in self.scopes])
        names = [s.name for s in self.scopes]
        self.scope_box.set("global" if "global" in names else "")
        self.show_scope()
        self.show_grammar()
        self.show_errors(errors, smap, crash)
        self.show_assembly()
        return not crash and not any(e.severity == "error" for e in errors)

    def show_tokens(self, tokens: list, smap) -> None:
        self.tokens.delete(*self.tokens.get_children())
        for t in tokens:
            source, line = smap.locate(t.line)
            where = "" if source is smap.files[0] else source.path + ":"
            self.tokens.insert("", "end", values=(f"{where}{line}:{t.col}", t.kind, repr(t.lexeme)))

    def show_errors(self, errors: list, smap, crash: str) -> None:
        self.errors.delete(0, "end")
        self.error_places = []
        self.editor.tag_remove("error", "1.0", "end")
        for e in errors:
            source, line = smap.locate(e.line)
            in_editor = source is smap.files[0]
            self.errors.insert("end", self.shown_name(f"{source.path}:{line}:{e.col}: {e.severity}: {e.message}"))
            self.error_places.append((line, e.col) if in_editor else None)
            if in_editor:
                self.editor.tag_add("error", f"{line}.0", f"{line}.0 lineend+1c")
        if crash:
            self.errors.insert("end", crash)
            self.error_places.append(None)
        count = self.errors.size()
        if not count:
            self.errors.insert("end", "No errors.")
        self.bottom.tab(0, text=f"Errors ({count})" if count else "Errors")
        if count:
            self.bottom.select(0)
        self.status.configure(text=f"{count} message(s)" if count else "OK")

    def jump_to_error(self) -> None:
        chosen = self.errors.curselection()
        if chosen and chosen[0] < len(self.error_places) and self.error_places[chosen[0]]:
            line, col = self.error_places[chosen[0]]
            self.editor.mark_set("insert", f"{line}.{col - 1}")
            self.editor.see("insert")
            self.editor.focus_set()

    def show_grammar(self) -> None:
        view = self.grammar_view.get()
        g = grammar.aql_grammar()
        if view == "Grammar":
            content = grammar.format_grammar(g) + "\n\n" + grammar.format_transformation()
        elif view == "FIRST / FOLLOW":
            content = grammar.format_first_follow(g)
        elif view == "LL(1) table":
            content = grammar.format_ll1_table(g)
        elif view == "LL(1) parse trace":
            header = f"{'Stack':>60} | {'Input':<40} | Action\n"
            content = header + "\n".join(self.trace) if self.trace else "Analyze a program first."
        else:
            content = self.slr_report()
        set_text(self.grammar_text, content)

    def slr_report(self) -> str:
        slr = slr_generator.build()
        parts = [slr_generator.format_tables(slr)]
        if self.tree is not None and self.errors.get(0) == "No errors.":
            end = self.tree.leaves()[-1]
            for expr in aql.assignment_exprs(self.tree):
                tokens = expr.leaves() + [end]
                parts.append("SLR(1) parse of: " + " ".join(t.lexeme for t in tokens[:-1]))
                parts.append("\n".join(slr_generator.parse(slr, tokens)[1]))
        return "\n\n".join(parts)

    # ---- parse tree ------------------------------------------------------------------------

    def show_parse_tree(self) -> None:
        self.outline.delete(*self.outline.get_children())
        self.tree_items = {}
        self.diagram.delete("all")
        if self.tree is None:
            return
        stack = [(self.tree, "")]
        while stack:
            node, parent = stack.pop()
            item = self.outline.insert(parent, "end", text=node_label(node), open=True)
            self.tree_items[item] = node
            for child in reversed(node.children):
                stack.append((child, item))
        self.draw_parse_tree(self.tree)

    def draw_selected(self) -> None:
        chosen = self.outline.selection()
        if chosen and chosen[0] in self.tree_items:
            self.draw_parse_tree(self.tree_items[chosen[0]])

    def draw_parse_tree(self, root: Node) -> None:
        count = 0
        stack = [root]
        while stack and count <= MAX_DRAWN:
            node = stack.pop()
            count += 1
            stack.extend(node.children)
        if count > MAX_DRAWN:
            self.diagram.delete("all")
            self.diagram.create_text(20, 20, anchor="nw", font=FONT,
                                     text="Too big to draw at once. Click a smaller node in the Outline.")
            self.diagram.configure(scrollregion=self.diagram.bbox("all"))
            return
        draw_tree(self.diagram, layout_parse_tree(root))

    # ---- symbol tables ---------------------------------------------------------------------

    def show_scope(self) -> None:
        chosen = [s for s in self.scopes if s.name == self.scope_box.get()]
        symbols = chosen[0].table.symbols() if chosen else []
        self.tables = symtab_views.build_tables(symbols)
        unordered, ordered, hashed, tree = self.tables

        def rows(items: list) -> str:
            return "\n".join(f"{i:3}  {s.name:<14} {s.kind} {s.type or '?'}" for i, s in enumerate(items))

        set_text(self.table_views[0], rows(unordered.items))
        set_text(self.table_views[1], rows(ordered.items))
        chains = []
        for i, chain in enumerate(hashed.table.buckets):
            chains.append(f"[{i:2}] " + " -> ".join(f"{s.name}:{s.type or '?'}" for s in chain))
        set_text(self.table_views[2], "\n".join(chains))
        draw_tree(self.table_views[3], layout_search_tree(tree.root))
        self.show_sheet()
        self.lookup_box.configure(values=[s.name for s in ordered.items])
        self.lookup_box.set("")
        self.lookup_result.configure(text=f"{len(symbols)} symbols. Pick a name to compare the searches."
                                     if symbols else "No symbols: analyze a program without errors.")

    def show_sheet(self) -> None:
        """The chosen scope as a table, rows in the order the chosen organization keeps them."""
        self.sheet.delete(*self.sheet.get_children())
        chosen = [s for s in self.scopes if s.name == self.scope_box.get()]
        if not chosen:
            return

        def place(line: int) -> str:
            source, real = self.smap.locate(line)
            return str(real) if source is self.smap.files[0] else f"{source.path}:{real}"

        rows = symtab_views.symbol_rows(chosen[0], self.references, place)
        unordered, ordered, hashed, tree = self.tables
        organization = self.organization.get()
        entries: list[tuple[str, str]] = []                # (name, where it sits)
        if organization == "Unordered list":
            entries = [(s.name, f"index {i}") for i, s in enumerate(unordered.items)]
        elif organization == "Ordered list":
            entries = [(s.name, f"index {i}") for i, s in enumerate(ordered.items)]
        elif organization == "Hash table":
            for i, chain in enumerate(hashed.table.buckets):
                entries += [(s.name, f"bucket {i}, link {j}") for j, s in enumerate(chain)]
        else:
            stack, node = [], tree.root                     # in-order walk: A-Z
            while stack or node:
                while node:
                    stack.append(node)
                    node = node.left
                node = stack.pop()
                left = node.left.sym.name if node.left else "-"
                right = node.right.sym.name if node.right else "-"
                entries.append((node.sym.name, f"left {left}, right {right}"))
                node = node.right
        for name, where in entries:
            self.sheet.insert("", "end", values=rows[name] + (where,))

    def look_up(self) -> None:
        name = self.lookup_box.get().strip()
        if not name or not self.tables:
            return
        results = [table.lookup(name) for table in self.tables]
        found = "found" if results[0][0] is not None else "not found"
        labels = ["unordered", "ordered", "hash", "tree"]
        counts = "   ".join(f"{label}: {count}" for label, (_, count) in zip(labels, results))
        self.lookup_result.configure(text=f"'{name}' {found}. Names compared -> {counts}")

    # ---- assembly, run, build --------------------------------------------------------------

    def show_assembly(self) -> None:
        """Filled only when the tab is open: generating the machine code takes the longest."""
        if self.phases.select() != str(self.asm_page) or self.asm_text.get("1.0", "end-1c"):
            return
        if self.tac is None:
            set_text(self.asm_text, "No machine code: analyze a program without errors.")
            return
        with tempfile.TemporaryDirectory() as folder:
            try:
                listing = build_exe(self.tac, os.path.join(folder, "listing.exe"), fast=self.level.get() == "-Ofast")
            except Exception as problem:
                listing = f"internal compiler error: {type(problem).__name__}: {problem}"
        set_text(self.asm_text, listing)

    def run(self) -> None:
        if self.process is None and self.analyze():
            path = self.source_file(self.run_name)
            if path:
                self.start(["run", path], path)

    def build(self) -> None:
        if self.process is None and self.save() and self.analyze():
            self.start(["build", self.path], self.path)

    def start(self, words: list[str], path: str) -> None:
        log = tempfile.TemporaryFile()
        command = [sys.executable.replace("pythonw.exe", "python.exe"), os.path.join(ROOT, "aql.py"),
                   self.level.get()] + words
        self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        set_text(self.output, "Running...")
        self.bottom.select(1)
        self.status.configure(text="Running...")
        self.wait(self.process, log, path)

    def wait(self, process: subprocess.Popen, log, path: str) -> None:
        if process.poll() is None:
            self.window.after(100, self.wait, process, log, path)
            return
        if self.process not in (process, None):     # stopped, and a newer run has started
            log.close()
            return
        log.seek(0)
        data = log.read(MAX_OUTPUT + 1)
        log.close()
        self.remove_temp(path)
        text = data[:MAX_OUTPUT].decode("utf-8", "replace").replace("\r\n", "\n")
        if len(data) > MAX_OUTPUT:
            text += "\n... (output cut)"
        end = "stopped" if self.process is None else f"finished with exit code {process.returncode}"
        set_text(self.output, self.shown_name(text) + f"\n[{end}]")
        self.status.configure(text=end.capitalize())
        self.process = None

    def stop(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None


def main() -> None:
    sys.setrecursionlimit(20000)          # parse trees of long programs are deep
    window = tk.Tk()
    ide = Ide(window)
    if len(sys.argv) > 1:
        ide.open(sys.argv[1])
    window.mainloop()


if __name__ == "__main__":
    main()
