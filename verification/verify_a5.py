"""
A5 수정 검증 스크립트
=====================

A5 오류: 한 moving domain에 reference 도메인이 여러 개일 때,
         bending residue / ratio / 회전각 출력이 쌍별 값이 아니라 덮어써진 값으로 나오던 문제.

검증 방법
  [1] 표적 테스트 : 한 moving domain에 reference가 2개인 상황을 인위로 만들어,
                    수정 후 코드와 수정 전 코드(git 기준 커밋)에 똑같이 실행하고 결과를 비교
  [2] 회귀 테스트 : CI 예제 5개를 수정 전/후 코드로 각각 실행해, 출력 파일이 같은지 비교

실행 (저장소 루트에서)
  python verification/verify_a5.py                  # [1] + [2] 전부 (약 2~5분)
  python verification/verify_a5.py --quick          # [1]만 (몇 초)
  python verification/verify_a5.py --base <커밋>    # 수정 전 기준 커밋 변경 (기본: 3ffec02 = A4 커밋)
  python verification/verify_a5.py --keep           # 임시 실행 폴더를 지우지 않고 경로 출력
"""
import argparse
import concurrent.futures
import filecmp
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import zipfile

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PKG = "src/DynDom1D_Python"
DEFAULT_BASE = "3ffec02"   # A5 직전 커밋 (A4 수정)
EXAMPLES = ["4akeA_2eckB", "1ctsA_2ctsA", "1ompA_1anfA", "1adgA_2ohxA", "1cdllA_1cllA"]
MARK = "@@A5RESULT@@"

# ---------------------------------------------------------------- 출력 꾸미기
USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text
OK = lambda t: c(t, "32")
NG = lambda t: c(t, "31")
DIM = lambda t: c(t, "90")
BOLD = lambda t: c(t, "1")

def width(text):
    """터미널 표시 폭 (한글 등 전각 문자는 2칸)"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)

def ljust(text, n):
    return text + " " * max(n - width(text), 1)

def header(title):
    print()
    print(BOLD("=" * 78))
    print(BOLD(title))
    print(BOLD("=" * 78))


# ================================================================ [1] 표적 테스트 본체
# 별도 프로세스에서 실행된다 (모듈을 monkeypatch 하므로 수정 전/후를 서로 격리).
def targeted_test(src_dir):
    import types
    import numpy as np

    src_dir = os.path.abspath(src_dir)
    sys.path.insert(0, src_dir)
    os.chdir(src_dir)
    import FileMngr
    import Clusterer as clmod
    from Domain import Domain

    # main.py는 import하면 분석이 바로 실행되므로, Engine 클래스 정의 부분까지만 실행
    src = open(os.path.join(src_dir, "main.py"), encoding="utf-8").read()
    src = src.split("files_dict = FileMngr.read_command_file()")[0]
    ns = {"__name__": "main_under_test"}
    exec(compile(src, "main.py", "exec"), ns)
    Engine = ns["Engine"]

    results = []
    def check(cid, name, cond, detail=""):
        results.append({"id": cid, "name": name, "ok": bool(cond), "detail": repr(detail)})

    # ---- 시나리오: Domain 1이 reference 0, 2 두 개를 가짐. (3,0)은 굽힘 잔기 없음
    PAIRS = [(2, 0), (1, 0), (1, 2), (3, 0)]
    RATIO = {(2, 0): 3.0, (1, 0): 2.1, (1, 2): 1.5, (3, 0): 4.0}
    ROT = {(2, 0): 10.0, (1, 0): 30.0, (1, 2): 45.0, (3, 0): 60.0}
    BEND = {(2, 0): [5, 6], (1, 0): [10, 11, 12], (1, 2): [40, 41], (3, 0): []}

    def make_domains():
        return [Domain(i, i, np.array([[i * 50, i * 50 + 30]])) for i in range(4)]

    class FakeHier:
        pairs = PAIRS
        def __init__(self, domains): pass
        def get_analysis_pairs(self): return list(FakeHier.pairs)
    clmod.HierarchicalDomainSystem = FakeHier

    def make_clusterer(domains):
        cl = clmod.Clusterer.__new__(clmod.Clusterer)
        cl.ratio = 1.0
        cl.atoms_to_use = ["CA"]
        cl.logger = None
        cl.domains = domains
        cl.mass_weighted_fit = lambda m, r: (None, "transformed")
        # 실제 check_ratios()를 실행하되, 좌표 계산만 쌍별로 정해진 ratio가 나오도록 대체
        cl.superimpose_domain = lambda tp, d: d
        cl.calc_domain_int_msf = lambda n, r: 0.0
        cl.calc_domain_ext_msf = lambda d, r: d.domain_id
        cl.calc_ext_int_ratio = lambda fe, fi, fn, de, di, dn: RATIO[(de, fe)]
        return cl

    # ---- 1. Clusterer
    domains = make_domains()
    cl = make_clusterer(domains)
    ok = cl.check_ratios_hierarchical(domains)
    check("1-1", "Clusterer: 모든 쌍 ratio 충족 → True 반환", ok is True, ok)
    check("1-2", "Clusterer: pair_ratios에 쌍별 ratio 저장", getattr(cl, "pair_ratios", None) == RATIO,
          getattr(cl, "pair_ratios", "속성 없음"))
    check("1-3", "Clusterer: moving_domain.ratio 대표값은 기존처럼 마지막 쌍(1.5)", domains[1].ratio == 1.5,
          domains[1].ratio)

    d_fail = make_domains()
    cl_fail = make_clusterer(d_fail)
    cl_fail.analysis_pairs = [(9, 9)]
    cl_fail.pair_ratios = {"이전 k": 1}
    cl_fail.calc_ext_int_ratio = lambda *a: 0.5
    ok = cl_fail.check_ratios_hierarchical(d_fail)
    check("1-4", "Clusterer: ratio 미달 k → pair_ratios·analysis_pairs 유지",
          ok is False and cl_fail.pair_ratios == {"이전 k": 1} and cl_fail.analysis_pairs == [(9, 9)],
          (ok, cl_fail.pair_ratios, cl_fail.analysis_pairs))

    cl_empty = make_clusterer(make_domains())
    cl_empty.pair_ratios = {(1, 0): 9.9}
    FakeHier.pairs = []
    ok = cl_empty.check_ratios_hierarchical(cl_empty.domains)
    FakeHier.pairs = PAIRS
    check("1-5", "Clusterer: 분석 쌍 없음 → pair_ratios = {} 초기화",
          ok is True and cl_empty.pair_ratios == {}, cl_empty.pair_ratios)

    # ---- 2. main: 회전축 결과
    class Dummy:
        def __getattr__(self, k): return lambda *a, **kw: Dummy()

    eng = Engine.__new__(Engine)
    eng.clusterer = cl
    cl.analysis_pairs = PAIRS
    cl.get_hierarchical_fixed_domain = lambda: 0
    eng.protein_1, eng.protein_2 = Dummy(), Dummy()
    eng.bending_residues_indices = {}
    eng.get_fixed_domain_transformations_specific = lambda d: types.SimpleNamespace(transform=None, rmsd=0.1)

    def fake_screw(m, r, p1, p2):
        k = (m.domain_id, r.domain_id)
        return {"rot_angle": ROT[k], "disp_vec": np.zeros(3), "point_on_axis": np.zeros(3),
                "screw_axis": np.array([0, 0, 1.0]), "translation": 1.0, "rmsd": 0.2,
                "moving_domain_id": k[0], "reference_domain_id": k[1],
                "screw_axis_tuple": (np.array([0, 0, 1.0]), ROT[k], np.zeros(3))}
    eng.analyze_domain_pair_screw_axis_with_storage = fake_screw
    eng.determine_domains_screw_axis_hierarchical()
    psr = cl.pair_specific_screw_results
    got = {k: psr[k].get("ratio") for k in PAIRS}
    check("2-1", "main: pair_specific_results[쌍]['ratio'] = 쌍별 ratio", got == RATIO, got)
    check("2-2", "main: rot_angle 대표값은 기존처럼 첫 쌍(30°)", domains[1].rot_angle == 30.0, domains[1].rot_angle)

    # ---- 3. main: 굽힘 잔기
    eng.analyze_bending_residues_for_pair = lambda m, r: list(BEND[(m.domain_id, r.domain_id)])
    ret = eng.determine_bending_residues_hierarchical()
    exp_union = {2: [5, 6], 1: [10, 11, 12, 40, 41]}
    check("3-1", "main: 도메인 기준 합집합 {1: [10,11,12,40,41]}", eng.bending_residues_indices == exp_union,
          eng.bending_residues_indices)
    check("3-2", "main: 반환값 = bending_residues_indices", ret == exp_union, ret)
    check("3-3", "main: moving_domain.bend_res = 합집합", domains[1].bend_res == [10, 11, 12, 40, 41],
          domains[1].bend_res)
    check("3-4", "main: 굽힘 잔기 없는 도메인 3은 합집합에 없고 bend_res 기본값 유지",
          3 not in eng.bending_residues_indices and domains[3].bend_res == {},
          (eng.bending_residues_indices.get(3), domains[3].bend_res))
    check("3-5", "main: self.pair_bending_residues 쌍별 저장 (빈 쌍 포함)",
          getattr(eng, "pair_bending_residues", None) == BEND, getattr(eng, "pair_bending_residues", "속성 없음"))
    got = {k: psr[k].get("bending_residues") for k in PAIRS}
    check("3-6", "main: pair_specific_results[쌍]['bending_residues'] 저장", got == BEND, got)

    # ---- 4. FileMngr: w5_info(.info)
    hinge_used = {}
    def fake_hinge(m, r, sa, pa, p1, bres):
        hinge_used[(m.domain_id, r.domain_id)] = bres.get(m.domain_id)  # find_hinge_residues가 실제로 읽는 값
        return []
    FileMngr.find_hinge_residues = fake_hinge
    FileMngr.calculate_closure_motion = lambda *a: (0.0, 0.0, 0.0)
    FileMngr._format_domain_residues = lambda d, p: "x"
    FileMngr._convert_bend_res_to_pdb_nums = lambda g, p: (g[0], g[-1])
    FileMngr.format_hinge_output = lambda h: []

    out = tempfile.mkdtemp(prefix="a5_targeted_")
    p1 = types.SimpleNamespace(name="P1", chain_param="A")
    os.makedirs(os.path.join(out, "P1_A_P2_B"))
    FileMngr.write_w5_info_file_with_closure(out, "P1", "A", "P2", "B", 5, 20, 1.0, ["CA"], domains, PAIRS, 0,
                                             p1, psr, eng.bending_residues_indices)
    txt = open(os.path.join(out, "P1_A_P2_B", "P1_A_P2_B.info"), encoding="utf-8").read()

    blocks = {}
    for chunk in txt.split("MOVING DOMAIN (RELATIVE TO Domain ")[1:]:
        ref = int(chunk.split(")")[0]) - 1
        mov = int(chunk.split("DOMAIN NUMBER: \t ")[1].split()[0]) - 1
        blocks[(mov, ref)] = chunk.split("-----")[0]

    def val(b, key):
        for line in b.splitlines():
            if line.startswith(key):
                return line.split("\t")[-1].strip()

    for k in PAIRS:
        b = blocks.get(k, "")
        bend = [l.split("\t")[-1] for l in b.splitlines() if l.startswith("BENDING RESIDUES: ")]
        exp_bend = [f"{g[0]} - {g[-1]}" for g in FileMngr.group_continuous_regions(BEND[k])] if BEND[k] else []
        r = val(b, "RATIO INTERDOMAIN")
        a = val(b, "ANGLE OF ROTATION")
        check(f"4{k}", f"info {k}: ratio = {RATIO[k]}", r == str(RATIO[k]), r)
        check(f"4{k}", f"info {k}: 회전각 = {ROT[k]}°", a == f"{ROT[k]} DEGREES", a)
        check(f"4{k}", f"info {k}: BENDING RESIDUES = {exp_bend}", bend == exp_bend, bend)
        check(f"4{k}", f"info {k}: hinge 계산에 쓰인 굽힘 잔기 = {BEND[k]}",
              (hinge_used.get(k) or []) == BEND[k], hinge_used.get(k))

    # ---- 5. FileMngr: PML
    FileMngr.write_arrows_pdb = lambda *a, **kw: os.path.join(out, "P1_A_P2_B", "P1_A_P2_B_arrows.pdb")
    FileMngr._generate_structure_coloring_commands_hierarchical = lambda *a, **kw: []
    pml = FileMngr.write_complete_pymol_script(out, p1, "P2", "B", domains, PAIRS, 0,
                                               eng.bending_residues_indices, 5, psr)
    lines = open(pml, encoding="utf-8").read().splitlines()
    status = [l.split(":")[1].strip(" °'") for l in lines if l.startswith("print '  Rotation:")]
    arrows = [l.split(":")[1].strip(" °") for l in lines if l.startswith("# Rotation:")]
    exp = [f"{ROT[k]:.1f}" for k in PAIRS]
    check("5-1", f"PML 상태 메시지 회전각 = {exp}", status == exp, status)
    check("5-2", f"PML 화살표 주석 회전각 = {exp}", arrows == exp, arrows)
    cmds = FileMngr._generate_arrow_commands_hierarchical(PAIRS, domains, 0, "a.pdb", "x")
    fb = [l.split(":")[1].strip(" °") for l in cmds if l.startswith("# Rotation:")]
    exp_fb = [f"{domains[m].rot_angle:.1f}" for m, _ in PAIRS]
    check("5-3", "PML: 쌍별 결과 없이 호출하면 기존 대표값 사용 (하위 호환)", fb == exp_fb, fb)

    shutil.rmtree(out, ignore_errors=True)
    print(MARK + json.dumps(results, ensure_ascii=False))


def run_targeted_in_subprocess(src_dir):
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--_targeted", src_dir],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):]), None
    return None, (p.stdout[-2000:] + p.stderr[-3000:])


# ================================================================ [2] 회귀 테스트
def run_examples(pkg_dir, log_prefix):
    """pkg_dir(복사본)에서 예제 5개를 차례로 실행. {예제: (exit code, 걸린 초)}"""
    out = os.path.join(pkg_dir, "output")
    shutil.rmtree(out, ignore_errors=True)  # 저장소에 있던 이전 결과 제거 → 이번 실행 결과만 비교
    status = {}
    for ex in EXAMPLES:
        shutil.copy(os.path.join(pkg_dir, "data", f"{ex}_command.txt"), os.path.join(pkg_dir, "data", "command.txt"))
        t = time.time()
        with open(f"{log_prefix}_{ex}.log", "w", encoding="utf-8") as log:
            p = subprocess.run([sys.executable, "main.py"], cwd=pkg_dir, stdout=log, stderr=subprocess.STDOUT,
                               timeout=900)
        status[ex] = (p.returncode, time.time() - t)
    return status


def compare_dirs(a, b):
    """clustering_logs를 제외한 모든 파일을 바이트 단위로 비교. (같은 파일, 다른 파일, 한쪽에만 있는 파일)"""
    def files(root):
        s = set()
        for d, dirs, fs in os.walk(root):
            dirs[:] = [x for x in dirs if x != "clustering_logs"]
            for f in fs:
                s.add(os.path.relpath(os.path.join(d, f), root).replace("\\", "/"))
        return s
    fa, fb = files(a), files(b)
    same, diff = [], []
    for f in sorted(fa & fb):
        (same if filecmp.cmp(os.path.join(a, f), os.path.join(b, f), shallow=False) else diff).append(f)
    return same, diff, sorted(fa ^ fb)


def final_pairs(info_path):
    """.info 파일에서 최종 분석 쌍 (moving, reference)을 0부터 세는 id로 추출"""
    pairs = []
    if not os.path.exists(info_path):
        return pairs
    txt = open(info_path, encoding="utf-8").read()
    for chunk in txt.split("MOVING DOMAIN (RELATIVE TO Domain ")[1:]:
        ref = int(chunk.split(")")[0]) - 1
        mov = int(chunk.split("DOMAIN NUMBER: \t ")[1].split()[0]) - 1
        pairs.append((mov, ref))
    return pairs


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description="A5 수정 검증")
    ap.add_argument("--base", default=DEFAULT_BASE, help=f"수정 전 기준 커밋 (기본 {DEFAULT_BASE})")
    ap.add_argument("--quick", action="store_true", help="[1] 표적 테스트만 실행")
    ap.add_argument("--keep", action="store_true", help="임시 실행 폴더를 남김")
    ap.add_argument("--_targeted", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._targeted:
        targeted_test(args._targeted)
        return 0

    repo = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                          cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    work = tempfile.mkdtemp(prefix="a5_verify_")

    # 수정 후 = 현재 작업 폴더의 코드, 수정 전 = git 기준 커밋의 코드
    after_dir = os.path.join(work, "after", "DynDom1D_Python")
    shutil.copytree(os.path.join(repo, PKG), after_dir, ignore=shutil.ignore_patterns("__pycache__"))
    zpath = os.path.join(work, "base.zip")
    r = subprocess.run(["git", "archive", "--format=zip", "-o", zpath, args.base, PKG], cwd=repo,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(NG(f"기준 커밋 '{args.base}'을 꺼낼 수 없습니다: {r.stderr.strip()}"))
        return 2
    with zipfile.ZipFile(zpath) as z:
        z.extractall(os.path.join(work, "before"))
    before_dir = os.path.join(work, "before", PKG)
    base_desc = subprocess.run(["git", "log", "-1", "--format=%h %s", args.base], cwd=repo,
                               capture_output=True, text=True).stdout.strip()

    print(BOLD("A5 수정 검증"))
    print(f"  수정 후 코드 : 현재 작업 폴더 ({PKG})")
    print(f"  수정 전 코드 : {base_desc}")
    all_ok = True

    # -------------------------------------------------------- [1]
    header("[1] 표적 테스트 — 한 moving domain에 reference가 여러 개인 상황")
    print("  시나리오: analysis_pairs = [(2,0), (1,0), (1,2), (3,0)]   ← Domain 1의 reference가 0, 2 두 개")
    print("            쌍별 ratio      = (2,0) 3.0 | (1,0) 2.1 | (1,2) 1.5 | (3,0) 4.0")
    print("            쌍별 회전각      = (2,0) 10° | (1,0) 30° | (1,2) 45° | (3,0) 60°")
    print("            쌍별 굽힘 잔기   = (2,0) [5,6] | (1,0) [10,11,12] | (1,2) [40,41] | (3,0) []")
    print(DIM("  각 함수의 실제 코드를 실행하고, 좌표 계산만 위 값이 나오도록 대체했습니다."))
    print()

    after_res, err_a = run_targeted_in_subprocess(after_dir)
    before_res, err_b = run_targeted_in_subprocess(before_dir)
    if after_res is None:
        print(NG("수정 후 코드에서 표적 테스트 실행 실패:\n") + err_a)
        return 1
    before_map = {(r["id"], r["name"]): r for r in (before_res or [])}

    print(f"  {ljust('검증 항목', 66)}{ljust('수정 후', 8)}수정 전")
    print("  " + "-" * 76)
    n_pass = 0
    for r in after_res:
        b = before_map.get((r["id"], r["name"]))
        a_txt = OK(" PASS ") if r["ok"] else NG(" FAIL ")
        b_txt = "  -   " if b is None else (DIM(" PASS ") if b["ok"] else c(" FAIL ", "33"))
        print(f"  {ljust(r['name'], 64)}{a_txt}  {b_txt}")
        if not r["ok"]:
            print(NG(f"      ↳ 수정 후 실제 값: {r['detail']}"))
        elif b is not None and not b["ok"]:
            print(DIM(f"      ↳ 수정 전 실제 값: {b['detail']}"))
        n_pass += r["ok"]
    n_bug = sum(1 for r in (before_res or []) if not r["ok"])
    print("  " + "-" * 76)
    res_line = f"  수정 후: {n_pass}/{len(after_res)} PASS"
    print(OK(res_line) if n_pass == len(after_res) else NG(res_line))
    if before_res is None:
        print(c("  수정 전 코드 실행 실패 (비교 생략)", "33"))
    else:
        print(f"  수정 전: {n_bug}개 FAIL  " + DIM("← A5 버그가 재현됨 (테스트가 버그를 실제로 잡아낸다는 확인)"))
    all_ok &= n_pass == len(after_res)

    # -------------------------------------------------------- [2]
    if not args.quick:
        header("[2] 회귀 테스트 — CI 예제 5개를 수정 전/후 코드로 실행해 출력 비교")
        print(DIM("  수정 전/후를 동시에 실행합니다. 몇 분 걸립니다..."))
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            fa = pool.submit(run_examples, after_dir, os.path.join(work, "after"))
            fb = pool.submit(run_examples, before_dir, os.path.join(work, "before"))
            st_a, st_b = fa.result(), fb.result()
        print(DIM(f"  완료 ({time.time() - t0:.0f}초)"))
        print()
        print(f"  {ljust('예제', 15)}{ljust('실행(후/전)', 15)}{ljust('출력 비교', 21)}최종 분석 쌍 (moving, reference)")
        print("  " + "-" * 76)
        multi_seen = False
        for ex in EXAMPLES:
            ea, eb = st_a[ex][0], st_b[ex][0]
            run_plain = ("OK" if ea == 0 else f"ERR{ea}") + "/" + ("OK" if eb == 0 else f"ERR{eb}")
            run_txt = (OK if ea == 0 and eb == 0 else NG)(f"{run_plain:<14}")
            # 출력 폴더 이름은 예제마다 대소문자가 달라서 폴더 목록에서 찾음 (예: 4ake_A_2eck_B, 1CTS_A_2CTS_A)
            outs_a = os.path.join(after_dir, "output")
            sub = [d for d in os.listdir(outs_a) if d.lower().replace("_", "").startswith(ex.lower()[:4])] \
                if os.path.isdir(outs_a) else []
            if not sub or ea or eb:
                print(f"  {ex:<14} {run_txt} " + NG("비교 불가 (로그: --keep 옵션으로 확인)"))
                all_ok = False
                continue
            d = sub[0]
            dir_a, dir_b = os.path.join(after_dir, "output", d), os.path.join(before_dir, "output", d)
            same, diff, only = compare_dirs(dir_a, dir_b)
            cmp_plain = f"동일 ({len(same)}개 파일)" if not diff and not only else f"다름 {len(diff) + len(only)}개"
            cmp_txt = (OK if not diff and not only else NG)(ljust(cmp_plain, 20))
            info = next((os.path.join(dir_a, f) for f in os.listdir(dir_a) if f.endswith(".info")), "")
            pairs = final_pairs(info)
            movers = [m for m, _ in pairs]
            multi = sorted({m for m in movers if movers.count(m) > 1})
            multi_seen |= bool(multi)
            pair_txt = ", ".join(f"({m},{r})" for m, r in pairs) + (c(f"  ← reference 여러 개: {multi}", "36") if multi else "")
            print(f"  {ex:<14} {run_txt} {cmp_txt} {pair_txt}")
            for f in diff + only:
                print(NG(f"      ↳ {f}"))
            all_ok &= not diff and not only
        print("  " + "-" * 76)
        if not multi_seen:
            print(DIM("  ※ 예제 5개는 최종 결과에서 모든 moving domain의 reference가 1개라 A5 상황이 생기지 않습니다."))
            print(DIM("    → 출력이 수정 전과 같아야 정상이며, 이는 A5 수정이 기존 결과를 바꾸지 않았다는 확인입니다."))
            print(DIM("    → reference가 여러 개인 경우는 [1] 표적 테스트로 검증합니다."))

    # -------------------------------------------------------- 결과
    header("최종 결과")
    print(OK("  ✔ A5 수정 검증 통과") if all_ok else NG("  ✘ 검증 실패 항목이 있습니다 (위 FAIL / 다름 참고)"))
    if args.keep:
        print(f"  임시 실행 폴더: {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
