import argparse
import os
import re
import shutil

BUILD_CFGS = ["parallel_sm", "pure_inflate_decode", "asm_kernel"]
CFG_SPAN = re.compile(r"cfg(_attr)?!?\s*\(")
ARCHES = re.compile(r'target_arch\s*=\s*"(x86_64|aarch64|x86)"')
FEATURES_LINE = "danger = []\n"


def rewrite_cfgs(text, archless):
    out, start = [], 0
    while True:
        match = CFG_SPAN.search(text, start)
        if not match:
            out.append(text[start:])
            return "".join(out)
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        span = text[match.start():end]
        for name in BUILD_CFGS:
            span = re.sub(rf'(?<![\w"=]){name}(?![\w"])', f'feature = "{name}"', span)
        if archless:
            span = ARCHES.sub('target_arch = "riscv64"', span)
        out.append(text[start:match.start()])
        out.append(span)
        start = end


def main():
    parser = argparse.ArgumentParser(
        description="Write gzippy's source as Danger compiles it: build-script cfgs as features, "
        "and with --archless every target_arch test false, so no core::arch code remains.")
    parser.add_argument("output", help="the directory to write; it must not exist")
    parser.add_argument("--archless", action="store_true")
    parser.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    arguments = parser.parse_args()
    repo, output = os.path.abspath(arguments.repo), os.path.abspath(arguments.output)
    shutil.copytree(os.path.join(repo, "src"), os.path.join(output, "src"))
    changed = 0
    for directory, _, files in os.walk(os.path.join(output, "src")):
        for name in files:
            if name.endswith((".dg", ".rs")):
                path = os.path.join(directory, name)
                text = open(path, encoding="utf-8").read()
                new = rewrite_cfgs(text, arguments.archless)
                if new != text:
                    changed += 1
                    open(path, "w", encoding="utf-8").write(new)
                # The fork treats a .dg root as a single model. Give its
                # Rust module loader ordinary names, leaving the model intact.
                if name.endswith(".dg") and name != "reorder_window.dg":
                    os.symlink(name, path[:-3] + ".rs")
    for group in ("crates", "stubs"):
        for crate in os.listdir(os.path.join(repo, "danger", group)):
            source = os.path.join(repo, "danger", group, crate, "src", "lib.dg")
            if os.path.isfile(source):
                dest = os.path.join(output, "rattle", group, crate, "src")
                os.makedirs(dest)
                shutil.copyfile(source, os.path.join(dest, "lib.rs"))
    manifest = open(os.path.join(repo, "Cargo.toml"), encoding="utf-8").read()
    if manifest.count(FEATURES_LINE) != 1:
        raise SystemExit("Cargo.toml has no `danger` feature to add the build-script cfgs beside")
    extra = "".join(f"{name} = []\n" for name in BUILD_CFGS)
    open(os.path.join(output, "Cargo.toml"), "w", encoding="utf-8").write(manifest.replace(FEATURES_LINE, FEATURES_LINE + extra))
    for entry in os.listdir(repo):
        if entry not in ("src", "Cargo.toml", "target", ".git"):
            os.symlink(os.path.join(repo, entry), os.path.join(output, entry))
    print(f"{output}: {changed} source files rewritten")


if __name__ == "__main__":
    main()
