''' 1. 입력 파일 및 파라미터 읽기
        FileMngr.py
        PDB 파일 2개, chain ID, 분석 설정
    2. Protein 객체 생성
        Protein.py
        두 단백질의 구조 및 잔기 정보 로딩
    3. 사용할 잔기 및 아미노산 서열 유사도 확인
        get_atoms_indices(), check_sequence_identity()
        비교 가능한 잔기와 원자 index 확보
    4. 전체 구조 정렬 및 sliding window 분석
        Superposition / QCP alignment
        국소 영역별 회전 행렬과 평행이동 벡터 계산
    5. 회전 행렬 → 회전 벡터 변환
        Rotation vector
        각 잔기 주변의 국소적인 구조 변화 표현
    6. 도메인 클러스터링 및 계층 분석
        Clusterer.py / HierarchySystem.py
        K-means 기반 도메인 분할 및 계층적 reference 관계 구성
    7. 도메인별 Screw Axis 계산
        determine_domains_screw_axis_hierarchical()
        회전각, 회전축, 회전축상의 점, 병진 성분 계산
    8. Bending Residues 분석
        determine_bending_residues_hierarchical()
        도메인 경계에서 구조 변화가 나타나는 잔기 탐색
    9. 최종 결과 생성
        FileMngr.py
        PDB, PyMOL Script, 분석 정보 파일 '''

import os
os.environ["OMP_NUM_THREADS"] = '1'
import math
# [C3 기존 코드] import FileMngr
import numpy as np
import gemmi
from difflib import SequenceMatcher
# [C3 기존 코드] from Clusterer import Clusterer
# [C3 기존 코드] from Protein import Protein
from scipy.spatial.transform import Rotation
# [C3 기존 코드] from clustering_logger import ClusteringLogger
# [C3 기존 코드] from HierarchySystem import HierarchicalDomainSystem
# [C3 수정] 다른 프로그램이 DynDom1D_Python 패키지로 불러올 때(__package__가 있을 때)는 상대 import(from . import ...),
#           python main.py로 직접 실행할 때는 기존처럼 파일 이름만 쓰는 import 사용
#           → "from DynDom1D_Python.main import Engine"과 "python main.py" 둘 다 동작
if __package__:
    from . import FileMngr
    from .Clusterer import Clusterer
    from .Protein import Protein
    from .clustering_logger import ClusteringLogger
    from .HierarchySystem import HierarchicalDomainSystem
else:
    import FileMngr
    from Clusterer import Clusterer
    from Protein import Protein
    from clustering_logger import ClusteringLogger
    from HierarchySystem import HierarchicalDomainSystem

class Engine:
    # 프로그램 초기화 함수 
    def __init__(self, input_path, output_path, pdb_1, chain_1, pdb_2, chain_2, k_means_n_init=1, k_means_max_iter=500,
                 window=5, domain=20, ratio=1.0, atoms="backbone"):
        # The atoms to be used for the program
        if atoms == "backbone":
            self.atoms_to_use = ["N", "CA", "C"]
        elif atoms == "ca":
            self.atoms_to_use = ["CA"]
        # [B1 추가] 지원하지 않는 atoms 값이면 self.atoms_to_use가 정의되지 않아 이후 AttributeError가 나므로, 즉시 명확한 오류를 발생시킴
        else:
            raise ValueError(f"Unsupported atoms value: {atoms!r} (expected 'backbone' or 'ca')")
        self.input_path = input_path # 입력 PDB 파일 위치 
        self.output_path = output_path # 분석 결과 저장 위치 
        self.k_means_n_init = k_means_n_init # 초기 중심점을 다르게 설정하여 몇 번 실행할지 
        self.k_means_max_iter = k_means_max_iter # 한 번 실행할 때 최대 몇 번 반복할지 
        self.window = window # sliding window 크기 
        self.domain = domain
        self.ratio = ratio
        # Initialise proteins
        self.protein_1: Protein = Protein(input_path, pdb_1, chain_1, self.atoms_to_use) # 단백질 1
        self.protein_2: Protein = Protein(input_path, pdb_2, chain_2, self.atoms_to_use) # 단백질 2 
        # Used to move Protein 2 into the coordinate space of Protein 1
        self.fitted_protein_2 = None # 단백질 1에 맞춰 정렬된 단백질 2
        # A object containing superimposition information between the whole protein chains
        self.chain_superimpose_result = None # 전체 단백질 정렬 결과 
        # List of arrays of gemmi.SupResult objects containing superimposition information between each residue
        self.slide_window_superimpose_results = [] # 각 sliding window의 정렬 결과 
        # Array of translation vectors
        self.translation_vecs = None # 각 sliding window의 평행이동 벡터 
        # Array of (3 x 3) rotation matrices 
        self.rotation_mats = None # 각 sliding window의 3x3 회전 행렬 
        # List of rotation vectors created from rotation_mats 
        self.rotation_vecs = None # 회전 행렬을 변환한 회전 벡터 
        # List of unit vectors of the rotation vectors
        self.unit_vectors = None # 회전 벡터의 단위 벡터 
        # Bending residues indices
        self.bending_residues_indices = {}
        self.pair_bending_residues = {} # [A5 추가] 도메인 쌍별 굽힘 잔기 ((동적, reference) → 굽힘 잔기)
        # Scaling of rotation vectors
        self.scaling = 0.0
        # Clusterer object
        self.clusterer = None 
        self.shared_logger = None

    # 프로그램 실행 함수 
    def run(self):
        """
        Runs the entire program. All operations happen based on Protein 1 conforming to Protein 2.
        :return:
        """
        # 변수 초기화 
        running = True
        res_ind_1, res_ind_2, res_names_1, res_names_2 = self.get_atoms_indices() # 사용할 단백질 1, 2의 잔기들 index 목록, 잔기들 이름 목록 
        self.check_sequence_identity(res_names_1, res_names_2) # 서열 유사도 검사 
        self.protein_1.utilised_residues_indices = res_ind_1 # 사용할 단백질 1의 잔기들 index 목록
        self.protein_2.utilised_residues_indices = res_ind_2 # 사용할 단백질 2의 잔기들 index 목록

        # [B4 수정] max_window = 사용할 잔기 개수 
        max_window = len(self.protein_1.utilised_residues_indices)

        while running:
            # [B4 기존 코드] (max_window 검사 없음)  
            #               클러스터링 실패 시 window를 +2씩 증가시키다가 window가 잔기 개수를 넘으면
            #               sliding window = 잔기 개수 - window + 1 = 0 이하 -> 빈 배열로 나중에 크래시가 나는 문제
            # [B4 수정] 매 반복 시작 시 window 크기가 max_window를 넘었는지 검사하고, 넘으면 에러를 냄
            if self.window > max_window:
                raise ValueError(
                    f"Window size ({self.window}) exceeds the number of utilised residues ({max_window}). "
                    f"Clustering could not find valid domains with any window size up to {max_window}."
                )
            self.get_slide_window_start_end_indices() # sliding window를 적용할 수 있는 시작, 끝 index 계산
            # Superimposes Protein 2 onto Protein 1, so they are in the same "space". The superimposed protein will be
            # called Protein S.
            self.superimpose_chains() # 전체 단백질 구조 정렬 
            # Slides a window over Protein 1's residues and Protein S's residues and superimposes them in each window.
            # This gets the superimposition results for each sliding window.
            self.sliding_window_superimpose_residues() # 단백질 구조 국소 정렬 
            # Obtain the rotation matrices from the superposition results
            self.get_transformations() # 단백질 구조 국소 정렬 결과를 numpy 배열로 변환  
            # Convert 3x3 rotation matrices to rotation vectors
            self.convert_rot_mats_to_vecs() # 회전 행렬을 회전 벡터로 변환 후 정규화하는 함수 
            # 
            # Write the rotation vectors to a pdb file
            FileMngr.write_rotation_vec_to_pdb(self.output_path, self.protein_1, self.protein_2.name, self.protein_2.chain_param, self.rotation_vecs)
            
            # 클러스터링 객체 초기화 
            # Initialise the Clustering class
            if not self.shared_logger: # 클러스터링 로그가 없는 경우 
                output_base = f"{self.protein_1.name}_{self.protein_1.chain_param}_{self.protein_2.name}_{self.protein_2.chain_param}"
                log_dir = os.path.join(self.output_path, output_base, "clustering_logs")
                protein_name = f"{self.protein_1.name}_{self.protein_1.chain_param}_{self.protein_2.name}_{self.protein_2.chain_param}"
                self.shared_logger = ClusteringLogger(log_dir, protein_name)

                # 클러스터 객체 생성 
                # Create clusterer with logging disabled
            self.clusterer: Clusterer = Clusterer(
                self.protein_1, self.protein_2, self.rotation_vecs, self.atoms_to_use,
                self.k_means_n_init, self.k_means_max_iter, self.window, self.domain, self.ratio,
                enable_logging=False  # Disable internal logger # Clusterer 내부 logger를 비활성화 
            )
            # Assign shared logger
            self.clusterer.logger = self.shared_logger # 외부에서 생성한 shared_logger를 할당 

            # 클러스터링 실행 
            self.clusterer.cluster()
            # [B3 기존 코드] if self.clusterer.clusterer_status == -1: # clusterer_status = -1 인 경우 => 실패
            # [B3 수정] max_k까지 유효한 도메인을 찾지 못하면 clusterer_status가 1로 남고 domains=[]인 채로 다음 단계에 진입해 크래시가 나던 문제
            #           -> 유효한 도메인을 찾지 못한 경우(not valid_domains_found)도 실패로 간주하여 window 크기를 +2 증가시켜 재시도
            if self.clusterer.clusterer_status == -1 or not self.clusterer.valid_domains_found: # 실패했거나 유효한 도메인을 찾지 못한 경우 => 실패
                if self.shared_logger:
                    self.shared_logger.log_window_change(
                        old_window=self.window,
                        new_window=self.window + 2, # window 크기 + 2 증가
                        # [B3 기존 코드] reason="Clustering failed, trying larger window"
                        # [B3 수정] 실패 원인을 구분해 로그에 기록
                        reason=("Clustering failed, trying larger window" if self.clusterer.clusterer_status == -1
                                else "No valid domains found up to max_k, trying larger window")
                    )
                
                self.window += 2  # window 크기 + 2 증가 
                continue

            # 계층적 회전축 계산 
            # screws = self.determine_domains_screw_axis()
            screws = self.determine_domains_screw_axis_hierarchical()

            # 계층적 굽힘 잔기 식별 (함수 내부에 굽힘 잔기 식별 함수 호출 있음)
            # self.determine_bending_residues()
            self.determine_bending_residues_hierarchical()
            
            # 최종 pdb 파일 생성 
            FileMngr.write_final_output_pdb(
                self.output_path,
                self.protein_1,
                self.fitted_protein_2,
                self.protein_2.name,
                self.protein_2.chain_param,
                self.protein_2.utilised_residues_indices
            )

            # PYMOL script 생성 
            try:
                result = FileMngr.write_complete_pymol_script(
                    self.output_path, self.protein_1, self.protein_2.name,
                    self.protein_2.chain_param, self.clusterer.domains,
                    self.clusterer.analysis_pairs, self.clusterer.get_hierarchical_fixed_domain(), # 최상위 계층 도메인 
                    self.bending_residues_indices, self.window, # 굽힘 잔기들 index 목록 
                    getattr(self.clusterer, 'pair_specific_screw_results', None)  # Pass pair-specific results # 도메인 쌍별 회전축 계산 결과
                )
            except Exception as e:
                print(f"ERROR in write_complete_pymol_script: {e}")
                import traceback
                traceback.print_exc()

            # 분석 결과 파일 생성 
            FileMngr.write_w5_info_file_with_closure(
                self.output_path, self.protein_1.name, self.protein_1.chain_param,
                self.protein_2.name, self.protein_2.chain_param, self.window, self.domain,
                self.ratio, self.atoms_to_use, self.clusterer.domains,
                self.clusterer.analysis_pairs, self.clusterer.get_hierarchical_fixed_domain(), # 최상위 계층 도메인 
                self.protein_1, 
                getattr(self.clusterer, 'pair_specific_screw_results', None),
                self.bending_residues_indices # 굽힘 잔기들 index 목록 
            )
            running = False
        return True
        
   # 서열 유사도 검사 함수 
    def check_sequence_identity(self, res_names_1, res_names_2):
        """
        Checks the sequence identity of the 2 protein chains.
        :return:
        """
        correct_hit = 0 # 같은 잔기 개수 

        # 잔기 1과 잔기 2를 순회  
        for i in range(len(res_names_1)): # 잔기 
            if res_names_1[i] == res_names_2[i]: # 잔기 종류가 같은 경우 => hit + 1 증가 
                correct_hit += 1
        similarity = correct_hit / len(res_names_1) # 서열 유사도 = 같은 잔기 개수 / 총 잔기 개수 
        ''' e.g., 단백질 1   | 단백질 2  | 일치 여부    
                   ALA       | ALA      |    O     
                   GLY       | GLY      |    O     
                   LEU       | VAL      |    X     
                   SER       | SER      |    O     
                   THR       | THR      |    O     이라면, 
                   Similarity = 4 / 5 = 0.8 '''

        # 서열 유사도 < 40% 인 경우 => 오류 
        if similarity < 0.4: # 0.04 -> 0.4 수정 
            raise ValueError("Sequence Identity less than 40%")

    # 사용할 단백질 1, 2의 잔기들 index 목록, 잔기들 이름 목록 반환 함수 
    def get_atoms_indices(self):
        """
        Get the indices of residues containing backbone atoms from the proteins. The residues can only be used if the sequence number of the
        residue the atom is in of Protein 1 and 2 are the same. This is to account for protein chains of different lengths.
        The sequence number of residues in the PDB format usually start at 1, but there will be polymer residues in
        protein chains that start at a number above 1 or even a negative value. Returns 4 lists.
        The indices of the residues with utilised CA atoms from proteins 1 and 2, and the residue names.
        The returned lists are the same size.

        Extra residues: Atoms in residues with sequence numbers 2 and above will be used
        Protein 1 Residue Sequence Numbers [ *  * * * 2 3 ...]
        Protein 2 Residue Sequence Numbers [-2 -1 0 1 2 3 ...]

        Missing residues: Atoms in residues with sequence number 5, 6, 7 will not be used
        Protein 1 Residue Sequence Numbers [ 1 2 3 4 * * * 8 9 ...]
        Protein 2 Residue Sequence Numbers [ 1 2 3 4 5 6 7 8 9 ...]

        :return utilised_res_ind_1: A list of indices of the residues in the
        :return utilised_res_ind_2:
        :return res_names_1:
        :return res_names_2:
        """
        # 변수 초기화 
        # Get the protein 1 and 2 polymer chains. This excludes residues which are only water.
        protein_1_polymer = self.protein_1.get_polymer() # 단백질 1의 잔기들 
        protein_2_polymer = self.protein_2.get_polymer() # 단백질 2의 잔기들 
        # Get the length of the polymers
        protein_1_size = len(protein_1_polymer) # 단백질 1의 잔기 길이 
        protein_2_size = len(protein_2_polymer)  # 단백질 2의 잔기 길이 
        # The indices to iterate the polymers
        index_1 = 0 # 단백질 1의 잔기 index
        index_2 = 0 # 단백질 2의 잔기 index 
        # Stores the index of the residues located in the chains
        utilised_res_ind_1 = [] # 사용할 단백질 1의 잔기들 index 목록 
        utilised_res_ind_2 = [] # 사용할 단백질 2의 잔기들 index 목록 
        # Stores the names of the residues
        res_names_1 = [] # 단백질 1의 잔기들 이름 목록 
        res_names_2 = [] # 단백질 2의 잔기들 이름 목록 

        # 단백질 1, 2의 잔기들을 순회 
        # Stops iterating at the end of the shorter protein chain
        while index_1 < protein_1_size and index_2 < protein_2_size: # 단백질 1, 2 중 잔기 길이가 더 짧은 길이만큼 
            # Get the sequence id number of the residue in the proteins
            # [C4 기존 코드] 잔기 번호(num)만 비교해서 삽입 코드(insertion code)가 다른 잔기(예: 52와 52A)를 같은 잔기로 취급함
            # res_num_1 = protein_1_polymer[index_1].seqid.num # 단백질 1의 잔기 번호
            # res_num_2 = protein_2_polymer[index_2].seqid.num # 단백질 2의 잔기 번호
            # [C4 수정] (잔기 번호, 삽입 코드) 튜플로 비교 -> 52, 52A, 52B, 53 을 서로 다른 잔기로 구분
            #           gemmi에서 삽입 코드가 없으면 icode = ' ' 이고, ' ' < 'A' < 'B' 이므로 52 < 52A < 52B < 53 순서가 유지됨
            res_num_1 = (protein_1_polymer[index_1].seqid.num, protein_1_polymer[index_1].seqid.icode) # 단백질 1의 (잔기 번호, 삽입 코드)
            res_num_2 = (protein_2_polymer[index_2].seqid.num, protein_2_polymer[index_2].seqid.icode) # 단백질 2의 (잔기 번호, 삽입 코드)

            # 단백질 1의 잔기 번호 < 단백질 2의 잔기 번호인 경우 => 단백질 1의 잔기 index + 1 증가 
            # If the residue number of the
            if res_num_1 < res_num_2:
                index_1 += 1
                continue
            # 단백질 2의 잔기 번호 < 단백질 1의 잔기 번호인 경우 => 단백질 2의 잔기 index + 1 증가 
            if res_num_2 < res_num_1:
                index_2 += 1
                continue

            # [B1 기존 코드] atoms_to_use가 항상 원자 3개(N, CA, C)라고 가정하고 [0], [1], [2]에 접근함
            #               atoms="ca"이면 atoms_to_use = ["CA"]라서 [1]에 접근할 때 IndexError 발생
            # n_found_1, ca_found_1, c_found_1 = False, False, False # 단백질 1의 잔기의 원자들 중 N, CA, C의 존재 여부
            # n_found_2, ca_found_2, c_found_2 = False, False, False # 단백질 2의 잔기의 원자들 중 N, CA, C의 존재 여부
            #
            # # 단백질 1의 잔기의 원자들 중 N, CA, C가 존재하는지 각각 확인
            # # 단백질 1의 잔기의 원자들을 순회
            # for a in protein_1_polymer[index_1]:
            #     if a.name == self.atoms_to_use[0] and not n_found_1: # N
            #         n_found_1 = True
            #     elif a.name == self.atoms_to_use[1] and not ca_found_1: # CA
            #         ca_found_1 = True
            #     elif a.name == self.atoms_to_use[2] and not c_found_1: # C
            #         c_found_1 = True
            #     if n_found_1 and ca_found_1 and c_found_1: # N, CA, C를 모두 찾으면 종료
            #         break
            #
            # # 단백질 2의 잔기의 원자들 중 N, CA, C가 존재하는지 각각 확인
            # # 단백질 2의 잔기의 원자들을 순회
            # for a in protein_2_polymer[index_2]:
            #     if a.name == self.atoms_to_use[0] and not n_found_2: # N
            #         n_found_2 = True
            #     elif a.name == self.atoms_to_use[1] and not ca_found_2: # CA
            #         ca_found_2 = True
            #     elif a.name == self.atoms_to_use[2] and not c_found_2: # C
            #         c_found_2 = True
            #     if n_found_2 and ca_found_2 and c_found_2: # N, CA, C를 모두 찾으면 종료
            #         break
            #
            # # 단백질 1, 2 모두 N, CA, C가 존재하는 경우
            # if n_found_1 and ca_found_1 and c_found_1 and n_found_2 and ca_found_2 and c_found_2:

            # [B1 수정] 원자 개수와 무관하게, atoms_to_use의 모든 원자가 잔기 안에 있는지 집합 포함 관계로 검사
            #           (backbone: {N, CA, C}, ca: {CA})
            required_atoms = set(self.atoms_to_use) # 사용할 원자 이름 집합
            all_found_1 = required_atoms <= {a.name for a in protein_1_polymer[index_1]} # 단백질 1의 잔기에 사용할 원자가 모두 존재하는지
            all_found_2 = required_atoms <= {a.name for a in protein_2_polymer[index_2]} # 단백질 2의 잔기에 사용할 원자가 모두 존재하는지

            # 단백질 1, 2 모두 사용할 원자가 존재하는 경우
            if all_found_1 and all_found_2:
                utilised_res_ind_1.append(index_1) # 사용할 단백질 1의 잔기들 index 목록에 추가 
                utilised_res_ind_2.append(index_2) # 사용할 단백질 2의 잔기들 index 목록에 추가 
                res_names_1.append(protein_1_polymer[index_1].name) # 단백질 1의 잔기들의 이름을 추가 
                res_names_2.append(protein_2_polymer[index_2].name) # 단백질 2의 잔기들의 이름을 추가 
            index_1 += 1 # 단백질 1의 잔기 index + 1 증가 
            index_2 += 1 # 단백질 2의 잔기 index + 1 증가 

        return utilised_res_ind_1, utilised_res_ind_2, res_names_1, res_names_2

    # sliding window를 적용할 수 있는 시작, 끝 index 계산 함수 
    def get_slide_window_start_end_indices(self):
        """
        Gets the start and end indices of the sliding windows using the index of the middle residue in each window.
        If window size is 5 and the length of the utilised residues is 431 (Index 430), the start and end indices are
        2 and 428 respectively.
        :return:
        """
        # 변수 초기화 
        window_size = self.window # window 크기 
        # The index of the middle residue in the sliding window
        window_mid_index = start_index = (window_size - 1) // 2 # window의 중앙 잔기 index = 시작 index 
        utilised_res_length = len(self.protein_1.utilised_residues_indices) # 사용할 잔기 개수 
        final_index = utilised_res_length + 1 - (window_size - window_mid_index) # 끝 index 

        self.protein_1.slide_window_residues_indices = (start_index, final_index) # 단백질 1의 (sliding window 시작, 끝 index) 쌍
        self.protein_2.slide_window_residues_indices = (start_index, final_index) # 단백질 2의 (sliding window 시작, 끝 index) 쌍
        ''' e.g., Window 크기: 5, 분석 대상 잔기 수: 431 이라면, 
                  start_index = (5 - 1) // 2 = 2, final_index = 431 + 1 - (5 - 2) = 429 '''

    # 전체 단백질 구조 정렬 함수 
    def superimpose_chains(self):
        """
        Superimposes the entire chain of Protein 2 onto Protein 1 using the backbone atoms to get Protein 2 in the same
        coordinate space of Protein 1. Saves the Protein 2 chain after transformation into fitting_protein_2.
        """
        # log_protein_position("Protein 1", self.protein_1, "Original position (never changes)")
        # log_protein_position("Protein 2", self.protein_2, "Original position (before whole-protein fit)")
        self.fitted_protein_2 = self.protein_2.get_chain() # 단백질 2
        fitted_protein_polymer = self.fitted_protein_2.get_polymer() # 단백질 2의 잔기들  
        ptype = fitted_protein_polymer.check_polymer_type() 

        # 단백질 1과 단백질 2의 잔기들 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고)
        self.chain_superimpose_result: gemmi.SupResult = gemmi.calculate_superposition(self.protein_1.get_polymer(),
                                                                                       fitted_protein_polymer,
                                                                                       ptype, gemmi.SupSelect.MainChain)
    
        # 계산된 변환 행렬을 단백질 2의 좌표 전체에 적용 => 단백질 2가 단백질 1의 좌표계에 맞춰짐 
        fitted_protein_polymer.transform_pos_and_adp(self.chain_superimpose_result.transform)
        
    # 단백질 구조 국소 정렬 
    def sliding_window_superimpose_residues(self):
        """
        Slides a window of a specified size over both protein chains. The backbone atoms of the residues in the
        sliding windows are superimposed to get the superposition results of the middle residue of each sliding window.
        :return:
        """
        # 변수 초기화 
        self.slide_window_superimpose_results = [] # 단백질 구조 국소 정렬 결과 
        window_size = self.window # window 크기 
        fitting_protein_polymer = self.protein_1.get_polymer() # The protein that will superimpose onto Protein S. # 단백질 1
        target_protein_polymer = self.fitted_protein_2.get_polymer() # 전체 단백질 구조 정렬이 완료된 단백질 2

        # window 개수만큼 순회 # window 개수: 사용할 잔기 개수 - window 크기 + 1
        # target_protein_polymer = self.protein_1.get_polymer()
        # For each window, get the residues' backbone atoms and get the superposition results.
        for r in range(len(self.protein_1.utilised_residues_indices) - window_size + 1):  # Number of iterations of the window
            # 변수 초기화 
            # Initialise an empty list that stores the backbone atoms' coordinates of the target protein
            # (The fitted protein 2)
            target_protein_polymer_atoms_pos = [] # 단백질 2의 잔기들의 원자 좌표들 목록 (전체 단백질 구조 정렬이 완료된 단백질 2)
            # Initialise an empty list that stores the backbone atoms' coordinates of the fitting protein
            # (The protein 1 that will fit onto the fitted protein 2)
            fitting_protein_polymer_atoms_pos = [] # 단백질 1의 잔기들의 원자 좌표들 목록 

            # window 내 잔기들을 순회 
            # For each residue in the window,
            for i in range(r, r+window_size): # 잔기 
                fitting_index = self.protein_1.utilised_residues_indices[i] # 사용할 단백질 1의 잔기 index 
                target_index = self.protein_2.utilised_residues_indices[i] # 사용할 단백질 2의 잔기 index (전체 단백질 구조 정렬이 완료된 단백질 2)
                
                # 사용할 원자들을 순회 
                # For each utilised atom in the residue,
                for a in self.atoms_to_use: # 원자 
                    # Append the atom coordinate to the lists
                    fitting_protein_polymer_atoms_pos.append(fitting_protein_polymer[fitting_index][a][0].pos) # 사용할 단백질 1의 잔기의 원자 좌표를 목록에 추가 
                    target_protein_polymer_atoms_pos.append(target_protein_polymer[target_index][a][0].pos) # 사용할 단백질 2의 잔기의 원자 좌표를 목록에 추가 (전체 단백질 구조 정렬이 완료된 단백질 2)
                    # target_protein_polymer_atoms_pos.append(target_protein_polymer[i].sole_atom(a).pos)

            # 단백질 1의 현재 window 내 잔기들의 원자들을 단백질 2의 현재 window 내 잔기들의 원자들에 맞춰 국소 정렬 (전체 단백질 구조 정렬이 완료된 단백질 2) # QCP 알고리즘 (README 부연 설명 참고)
            # Superimpose the atoms and append the result to list
            self.slide_window_superimpose_results.append(gemmi.superpose_positions(target_protein_polymer_atoms_pos,
                                                                                   fitting_protein_polymer_atoms_pos))
        ''' e.g., 비교 가능한 잔기가 10개이고 window가 5라면:
                  | window | 포함 잔기 |
                  | 1      | 1~5   |
                  | 2      | 2~6   |
                  | 3      | 3~7   |
                  | 4      | 4~8   |
                  | 5      | 5~9   |
                  | 6      | 6~10  |
                  => 총 6개의 window가 만들어짐 '''

    # 단백질 구조 국소 정렬 결과를 numpy 배열로 변환  
    def get_transformations(self):
        """
        Each window has a gemmi.SupResult object containing information of the superimposition which is representative
        of the middle residue of the window. This function is used to extract the numerical data of the objects
        for KMeans clustering. Specifically, the rotation matrix.
        :return:
        """
        # 단백질 구조 국소 정렬 결과를 numpy 배열로 변환 
        # Initialise the numpy arrays
        # Declare an empty array of rotation matrices
        self.rotation_mats = np.empty(shape=[len(self.slide_window_superimpose_results), 3, 3]) 
        # Declare an empty array of translation vectors
        self.translation_vecs = np.empty(shape=[len(self.slide_window_superimpose_results), 3])
        ''' e.g., window가 100개라면:
                  - rotation_mats: (100, 3, 3)
                  - translation_vecs: (100, 3) '''
        # For each SupResult
        for i in range(len(self.slide_window_superimpose_results)):
            # Get the rotation matrix and translation vector of the residue
            rot_mat: gemmi.Mat33 = self.slide_window_superimpose_results[i].transform.mat # 회전 행렬 
            trans_vec: gemmi.Vec3 = self.slide_window_superimpose_results[i].transform.vec # 평행이동 벡터 
            self.rotation_mats[i] = np.asarray(rot_mat.tolist()) 
            self.translation_vecs[i] = np.asarray(trans_vec.tolist())

    # 회전 행렬을 회전 벡터로 변환 후 정규화하는 함수 
    def convert_rot_mats_to_vecs(self):
        """
        Convert rotation matrices to rotation vectors, angles in degrees, and unit rotation vectors.
        :return:
        """
        self.rotation_vecs = Rotation.from_matrix(self.rotation_mats).as_rotvec(degrees=True) # 회전 행렬을 회전 벡터로 변환 
        self.unit_vectors = self.rotation_vecs / np.linalg.norm(self.rotation_vecs) # 단위 벡터

    # 회전축 계산 함수 
    ''' 각 동적 도메인이 어떤 축을 중심으로 얼마나 회전하고, 그 축을 따라 얼마나 이동했는지를 계산 
        1. 고정 도메인 정렬
           Protein 2의 좌표를 Protein 1의 고정 도메인에 맞춰 전체적으로 변환
        2. 동적 도메인 추출
           비교 대상인 동적 도메인의 잔기들을 각각 추출
        3. 동적 도메인 정렬
           Protein 1의 동적 도메인을 변환된 Protein 2의 동적 도메인에 QCP 기반 정렬
        4. 회전 및 변위 계산
           회전 행렬을 회전 벡터로 변환하고 원자 좌표의 변위 계산
        5. Screw Axis 계산
           회전축 방향, 축 위의 한 점, 회전각, 축 방향 이동량 계산
        6. 결과 저장
           도메인별 PDB 파일 생성 및 세 가지 구조 비교
        7. 반환
           각 동적 도메인의 Screw Axis 정보 반환 
        => 고정 도메인을 기준으로 전체 구조의 위치를 먼저 통일한 두 단백질에서 동적 도메인만 추가로 정렬하여 상대적인 움직임을 계산 '''
    def determine_domains_screw_axis(self):
        """
        Calculates the screw axis of the dynamic domains.
        This method is mostly redundant now, as the hierarchical system is used instead. It is kept as a fallback
        in case the hierarchical system does not work as expected.
        :return:
        """
        # 고정 도메인 정렬 변환 계산 
        # Get the transformations of the fixed domain of Protein 2 fitting to fixed domain of Protein 1
        fixed_domain_r: gemmi.SupResult = self.get_fixed_domain_transformations() 

        # 계산된 변환 행렬을 단백질 2의 좌표 전체에 적용 => 단백질 2가 단백질 1의 좌표계에 맞춰짐 
        self.fitted_protein_2 = self.protein_2.get_chain() # 단백질 2
        # Apply the fixed domain transformation to the fitted Protein 2 to save GLOBALLY for final output
        self.fitted_protein_2.get_polymer().transform_pos_and_adp(fixed_domain_r.transform) # 변환 행렬을 적용 

        # [B2 기존 코드] Engine 클래스(및 프로젝트 전체)에 log_fixed_domain_coordinates 메서드가 정의되어 있지 않아
        #               폴백 경로(determine_domains_screw_axis)가 실행되면 AttributeError 발생
        # self.log_fixed_domain_coordinates("After fixed-domain transformation")
        # [B2 수정] 존재하지 않는 디버그 로그 메서드 호출을 제거함 (계산 결과에는 영향 없음)

        # Get the slide chain of Protein 1 (remains in original position as reference)
        original_protein_1_slide_chain: gemmi.ResidueSpan = self.protein_1.get_slide_window_residues() # 단백질 1의 sliding window의 잔기들  
        # Get the slide chain of Protein 2 from original coordinates, then apply transformation
        transformed_protein_2_slide_chain: gemmi.ResidueSpan = self.protein_2.get_slide_window_residues() # '고정 도메인 정렬 변환이 적용된 단백질 2'의 sliding window의 잔기들 
        # 계산된 변환 행렬을 '고정 도메인 정렬 변환이 적용된 단백질 2'의 sliding window의 잔기들에 적용 => '고정 도메인 정렬 변환이 적용된 단백질 2'의 sliding window 잔기들이 단백질 1의 좌표계에 맞춰짐
        transformed_protein_2_slide_chain.transform_pos_and_adp(fixed_domain_r.transform)

        self.clusterer.domains[self.clusterer.fixed_domain].rmsd = fixed_domain_r.rmsd # 정렬 후 단백질 1, 2의 고정 도메인의 RMSD 

        domain_screw_axes = [] # 동적 도메인의 회전축 정보 목록 # 회전축 방향 벡터, 회전각, 회전축 위의 한 점 

        # 도메인들을 순회 
        # Go through each dynamic domain
        for domain in self.clusterer.domains: # 도메인 
            # 고정 도메인인 경우 => 무시 
            # Skip the fixed domain
            if domain.domain_id == self.clusterer.fixed_domain:
                continue
            """
            First thing to do is to fit Protein 1 onto the transformed Protein 2 so that we can find the displacement
            vectors between the initial positions of the dynamic domain atoms of Protein 1 and the final positions of 
            the dynamic domain atoms of Protein 1
            """
            # 3가지 도메인 chain 생성 
            # 단백질 1의 동적 도메인 잔기들 
            # Prepare an empty Protein chain that will contain the residues of the dynamic domain of Protein 1
            original_protein_1_domain_chain: gemmi.Chain = gemmi.Chain(self.protein_1.chain_param)
            # '단백질 2에 맞춰 정렬할 단백질 1'의 동적 도메인 잔기들 
            # Prepare an empty Protein chain that will contain the residues of the dynamic domain of Protein 1 fitted on 2
            transformed_protein_1_domain_chain: gemmi.Chain = gemmi.Chain(self.protein_1.chain_param)
            # '고정 도메인 정렬 변환이 적용된 단백질 2'의 동적 도메인 잔기들 
            # Prepare an empty Protein chain that will contain the residues of the dynamic domain of Protein 2 fitted on 1
            transformed_protein_2_domain_chain: gemmi.Chain = gemmi.Chain(self.protein_2.chain_param)

            # 값 채우기 
            # 동적 도메인의 segment들을 순회 
            # Go through each segment of the current dynamic domain
            for segment in domain.segments: # segment 
                # Add the residues
                for i in range(segment[0], segment[1] + 1): # 잔기
                    original_protein_1_domain_chain.add_residue(original_protein_1_slide_chain[i]) # 잔기를 단백질 1의 동적 도메인 잔기들에 추가 
                    transformed_protein_1_domain_chain.add_residue(original_protein_1_slide_chain[i]) # 잔기를 '단백질 2에 맞춰 정렬할 단백질 1'의 동적 도메인 잔기들에 추가
                    transformed_protein_2_domain_chain.add_residue(transformed_protein_2_slide_chain[i]) # 잔기를 '고정 도메인 정렬 변환이 적용된 단백질 2'의 동적 도메인 잔기들에 추가 

            # r: gemmi.SupResult = gemmi.superpose_positions(original_atoms, transformed_atoms)
            transformed_protein_1_domain_polymer: gemmi.ResidueSpan = transformed_protein_1_domain_chain.get_polymer() # 변환 행렬을 적용할 '단백질 2에 맞춰 정렬할 단백질 1'의 동적 도메인 잔기들
            transformed_protein_2_domain_polymer: gemmi.ResidueSpan = transformed_protein_2_domain_chain.get_polymer() # 변환 행렬을 적용할 '고정 도메인 정렬 변환이 적용된 단백질 2'의 동적 도메인 잔기들
            ptype = transformed_protein_1_domain_polymer.check_polymer_type()

            # 정렬 전에 단백질 1의 동적 도메인 잔기들 좌표들을 백업해놓기 
            # Save original coordinates BEFORE transformation - CRITICAL FIX
            original_coords_backup = []
            num_atoms_to_use = 4 
            for i in range(num_atoms_to_use): # 처음 4개의 잔기에서 각각 하나의 원자씩 선택 (atoms_to_use[0]: 사용할 원자의 첫 번째 원자)
                original_coords_backup.append(np.array([
                    transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.x, 
                    transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.y,
                    transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.z
                ]))
            ''' original_coords_backup = [np.array([x1, y1, z1]),
                                          np.array([x2, y2, z2]),
                                          np.array([x3, y3, z3]),
                                          np.array([x4, y4, z4])]'''

            # 단백질 1의 동적 도메인과 '고정 도메인 정렬 변환이 적용된 단백질 2의 동적 도메인'의 잔기들 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고)
            # Fit Protein 1 dynamic domain onto Transformed Protein 2 dynamic domain
            r: gemmi.SupResult = gemmi.calculate_superposition(transformed_protein_2_domain_polymer,
                                                                transformed_protein_1_domain_polymer, 
                                                                ptype, gemmi.SupSelect.MainChain)
            domain.rmsd = r.rmsd

            # 계산된 변환 행렬을 단백질 1의 동적 도메인 좌표 전체에 적용 => 단백질 1의 동적 도메인이 단백질 2의 동적 도메인 좌표계에 맞춰짐 
            # Transform the domain chain
            transformed_protein_1_domain_polymer.transform_pos_and_adp(r.transform)

            # 정렬 과정에서 얻은 회전 행렬을 회전 벡터로 저장 
            # Get the rotation matrix of the domain transformation and convert to rotation vector
            rot_vec = Rotation.from_matrix(np.asarray(r.transform.mat.tolist())).as_rotvec(degrees=True) 
            # Get the unit vector of the rotation vector
            # [B5 기존 코드] unit_rot_vec = rot_vec / math.sqrt(np.sum(rot_vec**2)) # 회전축의 단위 벡터: 회전축의 방향 # 회전축을 정규화
            # [B5 수정] 회전각이 0이면 rot_vec 크기가 0 -> 0으로 나누어 unit_rot_vec가 nan이 되므로, 분모 최솟값을 1e-10으로 제한 
            unit_rot_vec = rot_vec / max(math.sqrt(np.sum(rot_vec**2)), 1e-10) # 회전축의 단위 벡터: 회전축의 방향 # 회전축을 정규화
            rot_angle = np.linalg.norm(rot_vec) # 회전각: 회전 벡터의 크기 
            ''' e.g., rot_vec = np.array([0, 0, 30]) => z축을 기준으로 30도 회전 
                      unit_rot_vec = [0, 0, 1] => 회전축을 정규화 
                      rot_angle = 30 '''

            """
            Assuming the dynamic domains move as a rigid body, the translations for all atoms would be the same. No need
            to use all residues. Just 4 atoms/residues is fine. Either backbone atoms from 4 residues or just 4 atoms.
            """
            # 변수 초기화 
            transformed_coords = [] # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 좌표들 

            for i in range(num_atoms_to_use): # 처음 4개의 잔기에서 각각 하나의 원자씩 선택 (atoms_to_use[0]: 사용할 원자의 첫 번째 원자)
                transformed_coords.append(np.array([
                    transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.x, # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 x 좌표 
                    transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.y, # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 y 좌표 
                    transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.z  # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 z 좌표 
                ]))

            # 변위 벡터 계산 
            # Calculate displacement using saved coordinates - FIXED CALCULATION
            original_atom_coords = np.mean(original_coords_backup, axis=0) # 단백질 1의 동적 도메인 원자 좌표들을 x, y, z별로 평균 
            transformed_atom_coords = np.mean(transformed_coords, axis=0) # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 좌표들을 x, y, z별로 평균 
            ''' e.g., original_coords_backup = [[1, 2, 3],
                                                [3, 4, 5],
                                                [5, 6, 7],
                                                [7, 8, 9]] 이라면, original_atom_coords = [4, 5, 6] '''
            # Calculate the displacement vector
            disp_vec = transformed_atom_coords - original_atom_coords # 변위 벡터 = 정렬 후 원자 좌표 - 정렬 전 원자 좌표 

            # 회전축 방향의 평행이동량 계산 
            translation_component_value = np.sum(disp_vec * unit_rot_vec) # (변위 벡터 * 회전축의 단위 벡터) 내적 
            ''' e.g., disp_vec = [3, 4, 5]
                      unit_rot_vec = [0, 0, 1] 
                      => t = 3(0) + 4(0) + 5(1) = 5 
                      => z축 방향으로 5만큼 평행이동 '''

            # 회전축 방향의 평행이동량 벡터 변환 
            parallel_translation = unit_rot_vec * translation_component_value # 회전축의 단위 벡터 * 회전축 방향의 평행이동량 
            ''' e.g., parallel_translation = [0, 0, 5] '''

            # 회전 변위 계산 # 회전축과 수직인 방향 
            # Calculate difference between displacement and parallel translations to get rotational parts
            rotational_part = disp_vec - parallel_translation # 변위 벡터 - 평행이동 벡터 
            ''' e.g., rotational_part = [3, 4, 0] '''

            # 회전 변위의 크기 계산
            # Calculate the amplitude of rotation
            # [B5 기존 코드] rotation_amplitude = math.sqrt(np.sum(rotational_part**2))
            # [B5 수정] 회전 변위가 0이면 unit_rotational_part 계산에서 0으로 나누므로, 최솟값을 1e-10으로 제한 
            rotation_amplitude = max(math.sqrt(np.sum(rotational_part**2)), 1e-10)
            ''' e.g., A = sqrt(3^2 + 4^2) = 5 '''

            # 회전 변위의 단위 벡터 계산 
            # Calculate unit vector in direction of rotational part
            unit_rotational_part = rotational_part/rotation_amplitude # 회전 변위 / 회전 변위의 크기 
            ''' e.g., unit_rotational_part = [0.6, 0.8, 0] '''

            # 외적 계산 # (회전축과 수직인 방향, 회전축) 두 벡터에 수직인 방향  
            # Calculate vector in direction from atoms to axis
            cross_prod_axis = np.cross(unit_rotational_part, unit_rot_vec) #SWAPPED was previously unit_rot_vec, unit_rotational_part
                                                                           # (회전 변위의 단위 벡터, 회전축의 단위 벡터) 외적 
            # 회전각을 이용한 보정값 계산 # 보정값: 현의 중점에서 회전축까지의 벡터 
            h_tan = 2*math.tan(0.5*math.radians(rot_angle)) # 2 * tan(0.5 * rad(회전각))

            # [B5 기존 코드] 회전각이 0이면 h_tan = 0 -> 0으로 나누어 atoms_to_axis_direction, point_on_axis가 inf/nan이 됨
            # # 회전축 방향까지의 위치 벡터 계산
            # atoms_to_axis_direction = (rotation_amplitude*cross_prod_axis)/h_tan # (회전 변위의 크기 * 외적) / 보정값
            #
            # # 회전축 위의 한 점 계산
            # point_on_axis = original_atom_coords + (0.5 * rotational_part) - atoms_to_axis_direction # 평균 원자 좌표 + (0.5 * 회전 변위) - 회전축 방향까지의 위치 벡터
            # [B5 수정] h_tan이 0에 가까우면(회전이 사실상 없으면) 회전축이 정의되지 않으므로,
            #           0으로 나누지 않고 회전축 위의 점을 도메인 평균 원자 좌표로 대체
            if abs(h_tan) < 1e-10:
                atoms_to_axis_direction = np.zeros(3)
                point_on_axis = original_atom_coords.copy()
            else:
                # 회전축 방향까지의 위치 벡터 계산
                atoms_to_axis_direction = (rotation_amplitude*cross_prod_axis)/h_tan # (회전 변위의 크기 * 외적) / 보정값

                # 회전축 위의 한 점 계산
                point_on_axis = original_atom_coords + (0.5 * rotational_part) - atoms_to_axis_direction # 평균 원자 좌표 + (0.5 * 회전 변위) - 회전축 방향까지의 위치 벡터
                                                                                                

            domain.rot_angle = rot_angle # 회전각 
            domain.disp_vec = disp_vec # 변위 벡터
            domain.point_on_axis = point_on_axis # 회전축 위의 한 점 
            domain.screw_axis = unit_rot_vec # 회전축의 단위 벡터 
            domain.translation = translation_component_value # 회전축 방향의 평행이동량 

            # 동적 도메인의 회전축 정보 목록에 추가 
            domain_screw_axes.append((unit_rot_vec, rot_angle, point_on_axis)) 

            # pdb 파일 생성 
            # Create output filename
            domain_comparison_filename = f"domain_{domain.domain_id}_comparison.pdb"
            domain_comparison_path = os.path.join(self.output_path, 
                f"{self.protein_1.name}_{self.protein_1.chain_param}_{self.protein_2.name}_{self.protein_2.chain_param}",
                domain_comparison_filename)

            try:
                with open(domain_comparison_path, 'w') as f:
                    # Write header
                    f.write("REMARK Domain Motion Comparison\n")
                    f.write("REMARK Model 1: P1 Moving Domain (Original Position)\n") 
                    f.write("REMARK Model 2: P1 Moving Domain (Transformed Position)\n")
                    f.write("REMARK Model 3: P2 Moving Domain (Target Position)\n")

                    # MODEL 1: 원래 단백질 1의 동적 도메인 잔기들 
                    # MODEL 1: Original P1 domain position
                    f.write("MODEL        1\n")
                    atom_id = 1
                    for i, residue in enumerate(original_protein_1_domain_chain.get_polymer()): # 잔기 
                        for atom in residue: # 원자 
                            f.write(f"ATOM  {atom_id:5d} {atom.name:>4s} {residue.name:>3s} A{residue.seqid.num:4d}    "
                                f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}  1.00 50.00           {atom.element.name}\n")
                            atom_id += 1
                    f.write("ENDMDL\n")

                    # MODEL 2: 변환 행렬이 적용된 단백질 1의 동적 도메인 잔기들 
                    # MODEL 2: Transformed P1 domain position  
                    f.write("MODEL        2\n")
                    atom_id = 1
                    for i, residue in enumerate(transformed_protein_1_domain_polymer): # 잔기 
                        for atom in residue: # 원자 
                            f.write(f"ATOM  {atom_id:5d} {atom.name:>4s} {residue.name:>3s} B{residue.seqid.num:4d}    "
                                f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}  1.00 50.00           {atom.element.name}\n")
                            atom_id += 1
                    f.write("ENDMDL\n")

                    # MODEL 3: '고정 도메인 변환 정렬이 적용된 단백질 2'의 동적 도메인 잔기들 
                    # MODEL 3: P2 domain target position
                    f.write("MODEL        3\n") 
                    atom_id = 1
                    for i, residue in enumerate(transformed_protein_2_domain_polymer): # 잔기 
                        for atom in residue: # 원자 
                            f.write(f"ATOM  {atom_id:5d} {atom.name:>4s} {residue.name:>3s} C{residue.seqid.num:4d}    "
                                f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}  1.00 50.00           {atom.element.name}\n")
                            atom_id += 1
                    f.write("ENDMDL\n")
                    
                    f.write("END\n")
                
                print(f"Domain comparison saved to: {domain_comparison_path}")
                
            except Exception as e:
                print(f"Error saving domain comparison: {e}")

            

        return domain_screw_axes

    # 굽힘 잔기 식별 함수 
    # 고정 도메인과 동적 도메인 사이에서 굽힘이 발생하는 잔기들을 식별하는 함수 
    def determine_bending_residues(self):
        """
        Determine the bending residues between each fixed-dynamic domain pair.
        The rotation vectors of the fixed and dynamic domains are used to calculate the mean and
        :return:
        """
        # 변수 초기화 
        fixed_domain = self.clusterer.domains[self.clusterer.fixed_domain] # 고정 도메인 
        fixed_domain_segments = fixed_domain.segments # 고정 도메인의 segment들 
        # [A1 기존 코드] mid_point = (self.window - 1) // 2 # window의 중앙 잔기 offset
        # [A1 수정] segment index가 이미 sliding window index이므로 mid_point 오프셋 불필요 -> 사용 안 함

        # 고정 도메인의 segment들의 회전 벡터들 
        # [A1 기존 코드] fixed_domain_rot_vecs = self.rotation_vecs[fixed_domain_segments[0][0]+mid_point:fixed_domain_segments[0][1]+mid_point] # 고정 도메인의 첫 segment의 회전 벡터들
        # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
        fixed_domain_rot_vecs = self.rotation_vecs[fixed_domain_segments[0][0]:fixed_domain_segments[0][1]+1] # 고정 도메인의 첫 segment의 회전 벡터들 
        # 고정 도메인의 나머지 segment들의 회전 벡터들 
        # Get the rotation vectors of the fixed domain
        for i in range(1, fixed_domain_segments.shape[0]): 
            # [A1 기존 코드] rot_vecs = self.rotation_vecs[fixed_domain_segments[i][0]+mid_point:fixed_domain_segments[i][1]+mid_point]
            # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
            rot_vecs = self.rotation_vecs[fixed_domain_segments[i][0]:fixed_domain_segments[i][1]+1]
            fixed_domain_rot_vecs = np.append(fixed_domain_rot_vecs, rot_vecs, axis=0)

        # 고정 도메인의 segment들의 회전 벡터들의 평균 
        # Calculate mean of the fixed domain rotation vectors
        fixed_domain_mean = np.mean(fixed_domain_rot_vecs, axis=0) 

        # 고정 도메인의 segment들의 회전 벡터들의 편차 
        # fixed_domain_std = np.std(fixed_domain_rot_vecs)
        # Center the rotation vectors of the fixed domain
        fixed_domain_centered_vecs = fixed_domain_rot_vecs - fixed_domain_mean # 고정 도메인의 segment들의 회전 벡터들 - 평균 

        # 고정 도메인의 segment들의 회전 벡터들의 공분산 행렬 
        # Get the covariance and inversed covariance matrices
        fixed_domain_covar = np.cov(fixed_domain_centered_vecs.T)
        # 고정 도메인의 segment들의 회전 벡터들의 역공분산 행렬 
        # 분산이 큰 방향의 차이는 상대적으로 덜 중요하게, 분산이 작은 방향의 차이는 더 중요하게 반영 # 차이: 특정 방향의 회전 벡터가 원래 분포에서 얼마나 벗어났는지 
        fixed_domain_inv_covar = np.linalg.inv(fixed_domain_covar)

        # 도메인들을 순회 
        # For each dynamic domain,
        for domain in self.clusterer.domains: # 도메인 
            # 고정 도메인인 경우 => 무시 
            # Ignore the fixed domain
            if domain.domain_id == self.clusterer.fixed_domain:
                continue

            # 변수 초기화 
            bend_res_set = set() # 굽힘 잔기들 목록 
            self.bending_residues_indices[domain.domain_id] = [] # 굽힘 잔기들 index 목록 
            dyn_dom_segments = domain.segments # 동적 도메인의 segment들 
            # 동적 도메인의 segment들의 회전 벡터들 
            # [A1 기존 코드] dyn_dom_rot_vecs = self.rotation_vecs[dyn_dom_segments[0][0]+mid_point:dyn_dom_segments[0][1]+mid_point] # 동적 도메인의 첫 segment의 회전 벡터들
            # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
            dyn_dom_rot_vecs = self.rotation_vecs[dyn_dom_segments[0][0]:dyn_dom_segments[0][1]+1] # 동적 도메인의 첫 segment의 회전 벡터들 
            # 동적 도메인의 나머지 segment들의 회전 벡터들 
            for i in range(1, dyn_dom_segments.shape[0]):
                # [A1 기존 코드] rot_vecs = self.rotation_vecs[dyn_dom_segments[i][0]+mid_point:dyn_dom_segments[i][1]+mid_point]
                # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
                rot_vecs = self.rotation_vecs[dyn_dom_segments[i][0]:dyn_dom_segments[i][1]+1]
                dyn_dom_rot_vecs = np.append(dyn_dom_rot_vecs, rot_vecs, axis=0)

            # 동적 도메인의 segment들의 회전 벡터들의 평균 
            # Just like the fixed domain, calculate the mean, centered rotation vectors, covariance and inverse
            # covariance matrices
            dyn_dom_mean = np.mean(dyn_dom_rot_vecs, axis=0)

            # 동적 도메인의 segment들의 회전 벡터들의 편차 
            # dyn_dom_std = np.std(dyn_dom_rot_vecs)
            dyn_dom_centered_vecs = dyn_dom_rot_vecs - dyn_dom_mean # 동적 도메인의 segment들의 회전 벡터들 - 평균 

            # 동적 도메인의 segment들의 회전 벡터들의 공분산 행렬 
            dyn_dom_covar = np.cov(dyn_dom_centered_vecs.T)
            # 동적 도메인의 segment들의 회전 벡터들의 역공분산 행렬 
            # 분산이 큰 방향의 차이는 상대적으로 덜 중요하게, 분산이 작은 방향의 차이는 더 중요하게 반영 # 차이: 특정 방향의 회전 벡터가 원래 분포에서 얼마나 벗어났는지 
            dyn_dom_inv_covar = np.linalg.inv(dyn_dom_covar)

            # 굽힘 잔기들 식별 
            # 고정 도메인과 동적 도메인이 연결되는 경계 부분에서 시작해 안쪽으로 탐색 
            # Calculate the indices of the previous and next residues for each segment of the dynamic domain.
            dyn_dom_prev_indices = dyn_dom_segments[:, 0] - 1 # 동적 도메인 이전 잔기 index 
            dyn_dom_next_indices = dyn_dom_segments[:, 1] + 1 # 동적 도메인 다음 잔기 index
            ''' e.g., dyn_dom_segments = np.array([[51, 100],
                                                   [161, 200]]) 이라면, 
                      dyn_dom_prev_indices = [50, 160]
                      dyn_dom_next_indices = [101, 201]''' 

            # 고정 도메인의 다음 잔기가 동적 도메인의 잔기인지 확인 (고정 -> 동적)
            # Get the indices of the fixed domain segments that connects the fixed domain to the dynamic domain.
            # 1D Array of booleans where True means next index after fixed domain segment is dyn dom segment.
            fixed_next_is_dyn = np.isin(fixed_domain.segments[:, 1], dyn_dom_prev_indices) # 고정 도메인의 잔기 끝 index = 동적 도메인의 이전 잔기 index
            fixed_next_is_dyn_ind = np.where(fixed_next_is_dyn)[0] # 동적 도메인 이전인 고정 도메인의 segment index 
            ''' e.g., fixed_domain.segments = np.array([[0, 50],
                                                        [120, 160],
                                                        [220, 250]]) 이라면,
                      fixed_domain.segments[:, 1] = [50, 160, 250] 
                      fixed_next_is_dyn = [True, True, False] 
                      fixed_next_is_dyn_ind = [0, 1] '''

            # 고정 도메인의 이전 잔기가 동적 도메인의 잔기인지 확인 (고정 <- 동적)
            # 1D Array of booleans where True means previous index before fixed domain segment is dyn dom segment.
            fixed_prev_is_dyn = np.in1d(fixed_domain.segments[:, 0], dyn_dom_next_indices) # 고정 도메인의 잔기 시작 index = 동적 도메인의 다음 잔기 index
            fixed_prev_is_dyn_ind = np.where(fixed_prev_is_dyn)[0] # 동적 도메인 다음인 고정 도메인의 segment index 
            ''' e.g., fixed_domain.segments[:, 0] = [0, 120, 220]
                      fixed_prev_is_dyn = [False, False, False]
                      fixed_prev_is_dyn_ind = [] '''

            # 동적 도메인의 다음 잔기가 고정 도메인의 잔기인지 확인 (동적 -> 고정)
            # Get the indices of the dynamic domain segments that connects the dynamic domain to the fixed domain.
            # 1D Array of booleans where True means next index after dyn dom segment is fixed domain segment.
            dyn_next_is_fixed = np.in1d(dyn_dom_next_indices, fixed_domain.segments[:, 0]) # 동적 도메인의 다음 잔기 index = 고정 도메인의 잔기 시작 index
            dyn_next_is_fixed_ind = np.where(dyn_next_is_fixed)[0] # 고정 도메인 이전인 동적 도메인의 segment index 
            ''' e.g., fixed_domain.segments[:, 0] = [0, 120, 220] 
                      dyn_next_is_fixed = [False, False] 
                      dyn_next_is_fixed_ind = [] '''

            # 동적 도메인의 이전 잔기가 고정 도메인의 잔기인지 확인 (동적 <- 고정)
            # 1D Array of booleans where True means previous index before dyn dom segment is fixed domain segment.
            dyn_prev_is_fixed = np.in1d(dyn_dom_prev_indices, fixed_domain.segments[:, 1]) # 동적 도메인의 이전 잔기 index = 고정 도메인의 잔기 끝 index 
            dyn_prev_is_fixed_ind = np.where(dyn_prev_is_fixed)[0] # 고정 도메인 다음인 동적 도메인의 segment index 
            ''' e.g., fixed_domain.segments[:, 1] = [50, 160, 250] 
                      dyn_prev_is_fixed = [True, True] 
                      dyn_prev_is_fixed_ind = [0, 1] '''

            # 굽힘 잔기를 식별하는 기준 (README 부연 설명 참고)
            q_variance = 4.6

            # 동적 도메인 이전인 고정 도메인의 segment (고정 -> 동적)
            # Go backwards through the fixed domain residues of the segments
            for segment_ind in fixed_next_is_dyn_ind:
                segment = fixed_domain.segments[segment_ind] # 고정 도메인의 segment 
                bend_res_set.add(segment[1]) # 고정 도메인의 segment의 끝 index를 굽힘 잔기들 목록에 저장 
                for i in range(segment[1], segment[0] - 1, -1): # 끝 index부터 시작 index로 역순 탐색 
                    # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - fixed_domain_mean # 편차 = 잔기의 회전 벡터들 - 평균
                    # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                    centered_vec = self.rotation_vecs[i] - fixed_domain_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                    q_value = centered_vec @ fixed_domain_inv_covar @ centered_vec # Q-value 

                    # Q-value > 기준 인 경우 => 고정 도메인의 segment의 index를 굽힘 잔기들 목록에 저장 
                    if q_value > q_variance:
                        bend_res_set.add(i)
                    # Q-value <= 기준 인 경우 => 탐색 종료 
                    else:
                        break

            # 고정 도메인 다음인 동적 도메인의 segment (동적 <- 고정)
            # Go forwards through the dyn dom residues of the segments
            for segment_ind in dyn_prev_is_fixed_ind:
                segment = domain.segments[segment_ind] # 동적 도메인의 segment 
                bend_res_set.add(segment[0]) # 동적 도메인의 segment의 시작 index를 굽힘 잔기들 목록에 저장 
                # [A1-1 기존 코드] for i in range(segment[1], segment[0] + 1): 
                # [A1-1 수정] 시작값(끝 index)이 끝값(시작 index)보다 커서 range가 비어 탐색이 안 되던 문제 -> 시작 index부터 끝 index로 순차 탐색
                for i in range(segment[0], segment[1] + 1): # 시작 index부터 끝 index로 순차 탐색
                    # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - dyn_dom_mean # 편차 = 잔기의 회전 벡터들 - 평균
                    # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                    centered_vec = self.rotation_vecs[i] - dyn_dom_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                    q_value = centered_vec @ dyn_dom_inv_covar @ centered_vec # Q-value 

                    # Q-value > 기준 인 경우 => 동적 도메인의 segment의 index를 굽힘 잔기들 목록에 저장 
                    if q_value > q_variance:
                        bend_res_set.add(i)
                    # Q-value <= 기준 인 경우 => 탐색 종료
                    else:
                        break

            # 동적 도메인 다음인 고정 도메인의 segment (고정 <- 동적)
            # Go forwards through the fixed domain residues of the segments
            for segment_ind in fixed_prev_is_dyn_ind:
                segment = fixed_domain.segments[segment_ind] # 고정 도메인의 segment 
                bend_res_set.add(segment[0]) # 고정 도메인의 segment의 시작 index를 굽힘 잔기들 목록에 저장 
                for i in range(segment[0], segment[1] + 1): # 시작 index부터 끝 index로 순차 탐색 
                    # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - fixed_domain_mean # 편차 = 잔기의 회전 벡터들 - 평균
                    # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                    centered_vec = self.rotation_vecs[i] - fixed_domain_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                    q_value = centered_vec @ fixed_domain_inv_covar @ centered_vec # Q-value 

                    # Q-value > 기준 인 경우 => 고정 도메인의 segment의 index를 굽힘 잔기들 목록에 저장 
                    if q_value > q_variance:
                        bend_res_set.add(i)
                    # Q-value <= 기준 인 경우 => 탐색 종료
                    else:
                        break

            # 고정 도메인 이전인 동적 도메인의 segment (동적 -> 고정)
            # Go backwards through the dyn dom residues of the segments
            for segment_ind in dyn_next_is_fixed_ind:
                segment = domain.segments[segment_ind] # 동적 도메인의 segment 
                bend_res_set.add(segment[1]) # 동적 도메인의 segment의 끝 index를 굽힘 잔기들 목록에 저장 
                for i in range(segment[1], segment[0] - 1, -1): # 끝 index부터 시작 index로 역순 탐색 
                    # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - dyn_dom_mean # 편차 = 잔기의 회전 벡터들 - 평균
                    # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                    centered_vec = self.rotation_vecs[i] - dyn_dom_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                    q_value = centered_vec @ dyn_dom_inv_covar @ centered_vec # Q-value 

                    # Q-value > 기준 인 경우 => 동적 도메인의 segment의 index를 굽힘 잔기들 목록에 저장 
                    if q_value > q_variance:
                        bend_res_set.add(i)
                    # Q-value <= 기준 인 경우 => 탐색 종료
                    else:
                        break

            bend_res_set = list(bend_res_set)
            bend_res_set.sort()
            domain.bend_res = bend_res_set
            self.bending_residues_indices[domain.domain_id] = bend_res_set

    # 고정 도메인 정렬 변환 계산 함수 
    def get_fixed_domain_transformations(self):
        """
        Get the transformation of the fixed domain of protein 2 to protein 1
        :return:
        """
        # 변수 초기화 
        slide_window_1 = self.protein_1.get_slide_window_residues() # 단백질 1의 sliding window의 잔기들 
        slide_window_2 = self.protein_2.get_slide_window_residues() # 단백질 2의 sliding window의 잔기들 
        coords_1 = []
        coords_2 = []
        fixed_domain_id = self.clusterer.fixed_domain

        # 고정 도메인의 segment들을 순회 
        for s in self.clusterer.domains[fixed_domain_id].segments: # segment 
            for i in range(s[0], s[1] + 1): # 잔기 
                for a in self.atoms_to_use:  # 사용할 원자들 
                    coords_1.append(slide_window_1[i][a][0].pos) # 단백질 1의 sliding window의 i번째 잔기의 이름이 a인 원자 좌표 
                    coords_2.append(slide_window_2[i][a][0].pos) # 단백질 2의 sliding window의 i번째 잔기의 이름이 a인 원자 좌표 

        # 단백질 1과 2의 잔기 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고)
        r: gemmi.SupResult = gemmi.superpose_positions(coords_1, coords_2) 
        return r

    # 화살표 좌표 계산 함수 (여기서는 그냥 동적 도메인 잔기들 좌표들을 추출하고 있음. 미사용 함수 => 이후 화살표 좌표로 사용되는지는 다른 파일에서 확인)
    def get_arrow_coords(self):
        # 변수 초기화 
        polymer = self.protein_1.get_polymer() # 단백질 1의 잔기들 
        util_res = self.protein_1.utilised_residues_indices # 사용할 단백질 1의 잔기들 index 목록
        domains = self.clusterer.domains # 도메인 

        # 동적 도메인 잔기들 좌표들 저장 
        # 도메인들을 순회 
        for d in range(len(domains)): # 도메인 id 
            if domains[d].domain_id == self.clusterer.fixed_domain: # 고정 도메인인 경우 => 무시 
                continue
            domain = domains[d]
            coords = []
            for s in range(domain.segments.shape[0]): # segment 
                for i in range(domain.segments[s][0], domain.segments[s][1]+1): # 잔기 
                    index = util_res[i]
                    res = polymer[index]
                    for a in res: # 원자 
                        if a.name in self.atoms_to_use:
                            coords.append(a.pos.tolist()) 

    # 계층적 회전축 계산 함수 
    def determine_domains_screw_axis_hierarchical(self):
        """
        Modified screw axis determination using hierarchical reference system
        FIXED: Create fitted_protein_2 for each reference domain like original method
        """
        # 분석할 도메인 쌍이 없는 경우 => 회전축 계산 함수 호출해 반환 
        if not hasattr(self.clusterer, 'analysis_pairs') or not self.clusterer.analysis_pairs:
            print("No hierarchical analysis pairs found, falling back to original method")
            return self.determine_domains_screw_axis()

        # global reference 도메인: 최상위 계층 도메인 
        # Get global reference domain for final output fitting only
        global_reference_id = self.clusterer.get_hierarchical_fixed_domain() # 최상위 계층 도메인 id 
        global_reference_domain = self.clusterer.domains[global_reference_id] # 최상위 계층 도메인 

        # global reference 도메인 기준 정렬 
        # Perform initial global fit using global reference domain FOR FINAL OUTPUT ONLY
        global_fixed_domain_r = self.get_fixed_domain_transformations_specific(global_reference_domain) # 특정 reference 도메인 기준 정렬 계산 

        # 계산된 변환 행렬을 단백질 2의 좌표 전체에 적용 => 단백질 2가 global reference 도메인 기준으로 단백질 1의 좌표계에 맞춰짐
        # Apply the transformation to fitted_protein_2 for final output
        self.fitted_protein_2 = self.protein_2.get_chain() 
        self.fitted_protein_2.get_polymer().transform_pos_and_adp(global_fixed_domain_r.transform)

        # 정렬 후 단백질 1과 단백질 2의 RMSD 
        # Set RMSD for the global reference domain
        self.clusterer.domains[global_reference_id].rmsd = global_fixed_domain_r.rmsd

        # Get the original slide window for protein 1 (never changes)
        original_protein_1_slide_chain = self.protein_1.get_slide_window_residues() # 원래 단백질 1의 sliding window의 잔기들 

        # Store results per analysis pair instead of overwriting domain objects
        pair_specific_results = {} # 도메인 쌍들의 회전축 계산 결과 목록 

        # 도메인 쌍별 정렬, 회전축 계산 
        # Now analyze each domain pair using ITS OWN reference domain
        domain_screw_axes = [] # screw_axis_tuple 목록 # screw_axis_tuple: (unit_rot_vec, rot_angle, point_on_axis)
        # 분석할 도메인 쌍들을 순회 
        for moving_domain_id, reference_domain_id in self.clusterer.analysis_pairs: # 도메인 쌍: (동적 도메인, reference 도메인)
            # 변수 초기화 
            moving_domain = self.clusterer.domains[moving_domain_id] # 동적 도메인 
            reference_domain = self.clusterer.domains[reference_domain_id] # reference 도메인 

            # Get pair-specific transformation

            # reference 도메인 기준 정렬 
            pair_specific_transform = self.get_fixed_domain_transformations_specific(reference_domain) # 특정 reference 도메인 기준 정렬 계산

            # 계산된 변환 행렬을 단백질 2의 좌표 전체에 적용 => 단백질 2가 reference 도메인 기준으로 단백질 1의 좌표계에 맞춰짐
            # get_chain() resets protein 2 to original coordinates
            pair_fitted_protein_2 = self.protein_2.get_chain()
            pair_fitted_protein_2.get_polymer().transform_pos_and_adp(pair_specific_transform.transform)
            
            # 계산된 변환 행렬을 단백질 2의 sliding window 잔기들 좌표에 적용 => 단백질 2의 sliding window의 잔기들이 reference 도메인 좌표계에 맞춰짐 
            # Get slide window from original protein and apply the same transformation
            # (This ensures the slide window coordinates match the fitted protein coordinates)
            pair_specific_protein_2_slide_chain = self.protein_2.get_slide_window_residues() # 원래 단백질 2의 sliding window의 잔기들 
            pair_specific_protein_2_slide_chain.transform_pos_and_adp(pair_specific_transform.transform)

            # 도메인 쌍의 회전축 계산 
            # Perform domain-specific analysis using the correct reference frame
            screw_axis_data = self.analyze_domain_pair_screw_axis_with_storage( # 도메인 쌍별 회전축 계산 
                moving_domain, reference_domain, 
                original_protein_1_slide_chain, pair_specific_protein_2_slide_chain
            )
            # 계산 결과 저장 
            # Store results by analysis pair
            pair_key = (moving_domain_id, reference_domain_id)
            # [A5 추가] 도메인 쌍별 ratio 저장
            #          기존에는 pair_specific_results에 'ratio'가 없어 FileMngr가 항상 moving_domain.ratio(마지막 쌍의 값)를 출력함
            screw_axis_data['ratio'] = getattr(self.clusterer, 'pair_ratios', {}).get(pair_key, moving_domain.ratio)
            pair_specific_results[pair_key] = screw_axis_data

            domain_screw_axes.append(screw_axis_data['screw_axis_tuple']) # screw_axis_tuple: (unit_rot_vec, rot_angle, point_on_axis) 

        # Clusterer 객체에 도메인 쌍들의 회전축 계산 결과 저장 
        # Store pair-specific results for later use by output functions
        self.clusterer.pair_specific_screw_results = pair_specific_results

        # Domain 객체에 도메인 쌍들의 회전축 계산 결과 저장 
        # Assign "primary" screw axis to domain objects (for backward compatibility)
        # Choose the first analysis pair for each domain as the "primary" one
        assigned_domains = set() # 동적 도메인의 대표 결과 목록 
        ''' e.g., analysis_pairs = [(3, 0),
                                    (3, 1),
                                    (4, 1)] 이라면, 동적 도메인 3의 결과가 여러 개이므로 대표 결과 = 첫 번째 결과로 지정 ''' 
        # 분석할 도메인 쌍들을 순회 
        for moving_domain_id, reference_domain_id in self.clusterer.analysis_pairs:
            if moving_domain_id not in assigned_domains: # 동적 도메인이 대표 결과 목록에 없는 경우 
                pair_key = (moving_domain_id, reference_domain_id) # 도메인 쌍 
                results = pair_specific_results[pair_key] # 도메인 쌍의 회전축 계산 결과 

                # Domain 객체에 도메인 쌍의 회전축 계산 결과를 저장 
                # Assign to domain object for backward compatibility
                domain = self.clusterer.domains[moving_domain_id]
                domain.rot_angle = results['rot_angle'] 
                domain.disp_vec = results['disp_vec']
                domain.point_on_axis = results['point_on_axis']
                domain.screw_axis = results['screw_axis']
                domain.translation = results['translation']
                domain.rmsd = results['rmsd']
                
                assigned_domains.add(moving_domain_id) # 동적 도메인의 대표 결과 목록에 추가 
        return domain_screw_axes # screw_axis_tuple 목록 # screw_axis_tuple: (unit_rot_vec, rot_angle, point_on_axis)

    # 도메인 쌍별 회전축 계산 함수 
    ''' 고정 도메인을 기준으로 전체 구조의 위치를 먼저 통일한 두 단백질에서 동적 도메인만 추가로 정렬하여 상대적인 움직임을 계산 '''
    def analyze_domain_pair_screw_axis_with_storage(self, moving_domain, reference_domain, 
                                                    original_protein_1_slide_chain, transformed_protein_2_slide_chain):
        """
        Analyze screw axis for a specific domain pair and return all results without modifying domain objects
        """
        # 3가지 도메인 chain 생성 
        # Prepare domain chains exactly like the original method
        original_protein_1_domain_chain = gemmi.Chain(self.protein_1.chain_param) # 원래 단백질 1의 동적 도메인 잔기들
        transformed_protein_1_domain_chain = gemmi.Chain(self.protein_1.chain_param) # '단백질 2에 맞춰 정렬할 단백질 1'의 동적 도메인 잔기들 
        transformed_protein_2_domain_chain = gemmi.Chain(self.protein_2.chain_param) # 'reference 도메인 기준 정렬된 단백질 2'의 동적 도메인 잔기들

        # 동적 도메인의 segment들을 순회 
        # Add residues from the moving domain
        for segment in moving_domain.segments: # segment 
            for i in range(segment[0], segment[1] + 1): # 잔기 
                original_protein_1_domain_chain.add_residue(original_protein_1_slide_chain[i]) # 원래 단백질 1의 sliding window의 잔기를 원래 단백질 1의 동적 도메인 잔기들에 추가 
                transformed_protein_1_domain_chain.add_residue(original_protein_1_slide_chain[i]) # 원래 단백질 1의 sliding window의 잔기를 '단백질 2에 맞춰 정렬할 단백질 1'의 동적 도메인 잔기들에 추가
                transformed_protein_2_domain_chain.add_residue(transformed_protein_2_slide_chain[i]) # 'reference 도메인 기준 정렬된 단백질 2'의 sliding window 잔기를 'reference 도메인 기준 정렬된 단백질 2'의 동적 도메인 잔기들에 추가 

        # get_polymer() 호출하여 변수에 저장 
        # Get polymers
        transformed_protein_1_domain_polymer = transformed_protein_1_domain_chain.get_polymer() # '단백질 2에 맞춰 정렬할 단백질 1'의 동적 도메인 잔기들 
        transformed_protein_2_domain_polymer = transformed_protein_2_domain_chain.get_polymer() # 'reference 도메인 기준 정렬된 단백질 2'의 동적 도메인 잔기들
        ptype = transformed_protein_1_domain_polymer.check_polymer_type()

        # 정렬 전에 단백질 1의 동적 도메인 잔기들 좌표들을 백업해놓기 
        # Save original coordinates BEFORE transformation
        original_coords_backup = []
        num_atoms_to_use = 4
        for i in range(min(num_atoms_to_use, len(transformed_protein_1_domain_polymer))): # 최대 처음 4개의 잔기에서 각각 하나의 원자씩 선택 (atoms_to_use[0]: 사용할 원자의 첫 번째 원자)
            original_coords_backup.append(np.array([
                transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.x,
                transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.y,
                transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.z
            ]))

        # 단백질 1의 동적 도메인과 'reference 도메인 기준 정렬된 단백질 2의 동적 도메인'의 잔기들 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고)
        # Fit moving domain of protein 1 onto moving domain of protein 2
        r = gemmi.calculate_superposition(
            transformed_protein_2_domain_polymer,
            transformed_protein_1_domain_polymer, 
            ptype, 
            gemmi.SupSelect.MainChain
        )
        
        rmsd = r.rmsd        

        # 계산된 변환 행렬을 단백질 1의 동적 도메인 좌표 전체에 적용 => 단백질 1의 동적 도메인이 단백질 2의 동적 도메인 좌표계에 맞춰짐 
        # Transform the domain
        transformed_protein_1_domain_polymer.transform_pos_and_adp(r.transform) #CHECK ME
        
        # 정렬 과정에서 얻은 회전 행렬을 회전 벡터로 저장 
        # Calculate screw axis parameters using the same logic as original method
        rot_vec = Rotation.from_matrix(np.asarray(r.transform.mat.tolist())).as_rotvec(degrees=True)
        unit_rot_vec = rot_vec / max(math.sqrt(np.sum(rot_vec**2)), 1e-10) # 회전축의 단위 벡터: 회전축의 방향 # 회전축을 정규화 
        rot_angle = np.linalg.norm(rot_vec) # 회전각: 회전 벡터의 크기 
        ''' e.g., rot_vec = np.array([0, 0, 30]) => z축을 기준으로 30도 회전 
                    unit_rot_vec = [0, 0, 1] => 회전축을 정규화 
                    rot_angle = 30 '''

        # 변수 초기화 
        # Calculate displacement using saved coordinates
        transformed_coords = [] # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 좌표들 
        for i in range(min(num_atoms_to_use, len(transformed_protein_1_domain_polymer))): # 최대 처음 4개의 잔기에서 각각 하나의 원자씩 선택 (atoms_to_use[0]: 사용할 원자의 첫 번째 원자)
            transformed_coords.append(np.array([
                transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.x, # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 x 좌표 
                transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.y, # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 y 좌표 
                transformed_protein_1_domain_polymer[i][self.atoms_to_use[0]][0].pos.z # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 z 좌표 
            ]))

        # 정렬 전, 후의 좌표가 존재한 경우 
        if len(original_coords_backup) > 0 and len(transformed_coords) > 0:
            # 변위 벡터 계산 
            # Calculate displacement using the exact same logic as original method
            original_atom_coords = np.mean(original_coords_backup, axis=0) # 단백질 1의 동적 도메인 원자 좌표들을 x, y, z별로 평균 
            transformed_atom_coords = np.mean(transformed_coords, axis=0) # 변환 행렬이 적용된 단백질 1의 동적 도메인 원자 좌표들을 x, y, z별로 평균
            ''' e.g., original_coords_backup = [[1, 2, 3],
                                                [3, 4, 5],
                                                [5, 6, 7],
                                                [7, 8, 9]] 이라면, original_atom_coords = [4, 5, 6] '''
            disp_vec = transformed_atom_coords - original_atom_coords # 변위 벡터 = 정렬 후 원자 좌표 - 정렬 전 원자 좌표 

            # 회전축 방향의 평행이동량 계산 
            translation_component_value = np.sum(disp_vec * unit_rot_vec) # (변위 벡터 * 회전축의 단위 벡터) 내적 
            ''' e.g., disp_vec = [3, 4, 5]
                      unit_rot_vec = [0, 0, 1] 
                      => t = 3(0) + 4(0) + 5(1) = 5 
                      => z축 방향으로 5만큼 평행이동 '''

            # 회전축 방향의 평행이동량 벡터 변환  
            parallel_translation = unit_rot_vec * translation_component_value # 회전축의 단위 벡터 * 회전축 방향의 평행이동량 
            ''' e.g., parallel_translation = [0, 0, 5] '''

            # 회전 변위 계산 # 회전축과 수직인 방향  
            rotational_part = disp_vec - parallel_translation # 변위 벡터 - 평행이동량 벡터 
            ''' e.g., rotational_part = [3, 4, 0] '''

            # 회전 변위의 크기 계산 
            rotation_amplitude = max(math.sqrt(np.sum(rotational_part**2)), 1e-10)
            ''' e.g., A = sqrt(3^2 + 4^2) = 5 '''

            # 회전 변위의 단위 벡터 계산 
            unit_rotational_part = rotational_part / rotation_amplitude # 회전 변위 / 회전 변위의 크기 
            ''' e.g., unit_rotational_part = [0.6, 0.8, 0] '''

            # 외적 계산 # (회전축과 수직인 방향, 회전축) 두 벡터에 수직인 방향  
            # Calculate point on axis using the same logic as original
            cross_prod_axis = np.cross(unit_rotational_part, unit_rot_vec) # (회전 변위의 단위 벡터, 회전축의 단위 벡터) 외적  

            # 회전각을 이용한 보정값 계산 # 보정값: 현의 중점에서 회전축까지의 벡터 
            h_tan = 2 * math.tan(0.5 * math.radians(rot_angle))  # rot_angle is already in degrees # 2 * tan(0.5 * rad(회전각))

            # [B5 기존 코드] 회전각이 0이면 h_tan = 0 -> 0으로 나누어 atoms_to_axis_direction, point_on_axis가 inf/nan이 됨
            # # 회전축 방향까지의 위치 벡터 계산
            # atoms_to_axis_direction = (rotation_amplitude * cross_prod_axis) / h_tan # (회전 변위의 크기 * 외적) / 보정값
            #
            # # 회전축 위의 한 점 계산
            # point_on_axis = original_atom_coords + (0.5 * rotational_part) - atoms_to_axis_direction # 평균 원자 좌표 + (0.5 * 회전 변위) - 회전축 방향까지의 위치 벡터
            # [B5 수정] h_tan이 0에 가까우면(회전이 사실상 없으면) 회전축이 정의되지 않으므로,
            #           0으로 나누지 않고 회전축 위의 점을 도메인 평균 원자 좌표로 대체
            if abs(h_tan) < 1e-10:
                atoms_to_axis_direction = np.zeros(3)
                point_on_axis = original_atom_coords.copy()
            else:
                # 회전축 방향까지의 위치 벡터 계산
                atoms_to_axis_direction = (rotation_amplitude * cross_prod_axis) / h_tan # (회전 변위의 크기 * 외적) / 보정값

                # 회전축 위의 한 점 계산
                point_on_axis = original_atom_coords + (0.5 * rotational_part) - atoms_to_axis_direction # 평균 원자 좌표 + (0.5 * 회전 변위) - 회전축 방향까지의 위치 벡터
                                                                                                
            # Return all results as a dictionary instead of modifying domain object
            return {
                'rot_angle': rot_angle, # 회전각 
                'disp_vec': disp_vec, # 변위 벡터
                'point_on_axis': point_on_axis, # 회전축 위의 한 점 
                'screw_axis': unit_rot_vec, # 회전축의 단위 벡터 
                'translation': translation_component_value, # 회전축 방향의 평행이동량 
                'rmsd': rmsd, 
                'moving_domain_id': moving_domain.domain_id, # 동적 도메인 id
                'reference_domain_id': reference_domain.domain_id, # reference 도메인 id 
                'screw_axis_tuple': (unit_rot_vec, rot_angle, point_on_axis) 
            }

        # 정렬 전, 후의 좌표가 존재하지 않는 경우 
        else:
            print("Warning: Could not calculate screw axis parameters - insufficient coordinates")
            return {
                'rot_angle': 0,
                'disp_vec': np.array([0, 0, 0]),
                'point_on_axis': np.array([0, 0, 0]),
                'screw_axis': np.array([0, 0, 1]),
                'translation': 0,
                'rmsd': rmsd,
                'moving_domain_id': moving_domain.domain_id,
                'reference_domain_id': reference_domain.domain_id,
                'screw_axis_tuple': (np.array([0, 0, 1]), 0, np.array([0, 0, 0]))
            }

    # 특정 reference 도메인 기준 정렬 계산 함수 
    def get_fixed_domain_transformations_specific(self, specific_domain):
        """
        Get transformation for a specific domain (not necessarily the global fixed domain)
        """
        # 변수 초기화 
        slide_window_1 = self.protein_1.get_slide_window_residues() # 단백질 1의 sliding window의 잔기들 
        slide_window_2 = self.protein_2.get_slide_window_residues() # 단백질 2의 sliding window의 잔기들 
        coords_1 = [] # 단백질 1의 sliding window의 잔기들 좌표 목록 
        coords_2 = [] # 단백질 2의 sliding window의 잔기들 좌표 목록 

        # 특정 reference 도메인의 segment들을 순회 
        for s in specific_domain.segments: # segment 
            for i in range(s[0], s[1] + 1): # 잔기 
                for a in self.atoms_to_use: # 원자 
                    coords_1.append(slide_window_1[i][a][0].pos) # 단백질 1의 sliding window의 잔기들 좌표 목록에 추가 
                    coords_2.append(slide_window_2[i][a][0].pos) # 단백질 2의 sliding window의 잔기들 좌표 목록에 추가 

        # 단백질 1과 2의 잔기 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고)
        r = gemmi.superpose_positions(coords_1, coords_2)
        return r

    # 계층적 굽힘 잔기 식별 함수 
    # reference 도메인과 동적 도메인 사이에서 굽힘이 발생하는 잔기들을 식별하는 함수 
    def determine_bending_residues_hierarchical(self):
            """
            Modified bending residue determination using hierarchical references
            """
            # 분석할 도메인 쌍이 없는 경우 => 굽힘 잔기 식별 함수를 호출해 사용 
            if not hasattr(self.clusterer, 'analysis_pairs') or not self.clusterer.analysis_pairs:
                print("No hierarchical analysis pairs found, falling back to original method")
                return self.determine_bending_residues()
        
            # Calculate bending residues for each domain pair
            all_bending_residues = {} # 계층적 굽힘 잔기들 목록 (동적 도메인 id → 모든 쌍의 굽힘 잔기 합집합)
            pair_bending_residues = {} # [A5 추가] 도메인 쌍별 굽힘 잔기 목록 ((동적, reference) → 굽힘 잔기)

            # 분석할 도메인 쌍들을 순회 # 도메인 쌍: (동적 도메인, reference 도메인)
            for moving_domain_id, reference_domain_id in self.clusterer.analysis_pairs:
                # 변수 초기화 
                moving_domain = self.clusterer.domains[moving_domain_id] # 동적 도메인 
                reference_domain = self.clusterer.domains[reference_domain_id] # reference 도메인 
                bending_residues = self.analyze_bending_residues_for_pair(moving_domain, reference_domain) # 도메인 쌍의 굽힘 잔기 식별

                # 계층적 굽힘 잔기들이 있는 경우 => 계층적 굽힘 잔기들 목록에 저장
                # [A5 기존 코드] moving_domain_id만 key로 사용해 덮어씀
                #               → 한 동적 도메인에 reference 도메인이 여러 개면 마지막 쌍의 결과만 남음
                '''              e.g., analysis_pairs = [(3, 0), (3, 1)]
                                       (3, 0) → [10, 11, 12] 저장
                                       (3, 1) → [40, 41]     저장
                                       → all_bending_residues[3] = [40, 41]  # ❌ (3, 0)의 굽힘 잔기 [10, 11, 12] 사라짐 '''
                # if bending_residues:
                #     all_bending_residues[moving_domain_id] = bending_residues
                #     moving_domain.bend_res = bending_residues # 동적 도메인 객체에 저장
                # [A5 수정] 1. 동적 도메인 기준 합집합으로 누적 (PyMOL 색칠 등 도메인 단위에서 사용)
                #           2. (동적, reference) 쌍 기준으로도 따로 저장 (w5_info의 쌍별 출력에서 사용)
                pair_key = (moving_domain_id, reference_domain_id)
                pair_bending_residues[pair_key] = bending_residues # 도메인 쌍별 굽힘 잔기
                pair_results = getattr(self.clusterer, 'pair_specific_screw_results', None)
                if pair_results is not None and pair_key in pair_results:
                    pair_results[pair_key]['bending_residues'] = bending_residues # 도메인 쌍별 회전축 계산 결과에도 저장
                if bending_residues:
                    merged = set(all_bending_residues.get(moving_domain_id, [])) | set(bending_residues) # 합집합
                    all_bending_residues[moving_domain_id] = sorted(merged)
                    moving_domain.bend_res = all_bending_residues[moving_domain_id] # 동적 도메인 객체에 저장 (합집합)

            # [A5 추가] 도메인 쌍별 굽힘 잔기 저장
            self.pair_bending_residues = pair_bending_residues

            # Store all bending residues
            self.bending_residues_indices = all_bending_residues
        
            return all_bending_residues

    # 특정 도메인 쌍(동적 도메인, reference 도메인)의 굽힘 잔기 식별 함수 
    def analyze_bending_residues_for_pair(self, moving_domain, reference_domain):
        """
        Analyze bending residues for a specific domain pair using the same statistical approach
        as the original method but for hierarchical pairs
        """
        # 변수 초기화 
        # [A1 기존 코드] mid_point = (self.window - 1) // 2 # window의 중앙 잔기 offset
        # [A1 수정] segment index가 이미 sliding window index이므로 mid_point 오프셋 불필요 -> 사용 안 함
        q_variance = 4.6  # Same threshold as original # 굽힘 잔기를 식별하는 기준 (README 부연 설명 참고)
        
        # Calculate reference domain statistics
        reference_segments = reference_domain.segments # reference 도메인의 segment들 
        # reference 도메인의 segment들의 회전 벡터들
        # [A1 기존 코드] reference_rot_vecs = self.rotation_vecs[reference_segments[0][0]+mid_point:reference_segments[0][1]+mid_point] # reference 도메인의 첫 segment의 회전 벡터들
        # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
        reference_rot_vecs = self.rotation_vecs[reference_segments[0][0]:reference_segments[0][1]+1] # reference 도메인의 첫 segment의 회전 벡터들 
        # reference 도메인의 나머지 segment들의 회전 벡터들 
        for i in range(1, reference_segments.shape[0]): 
            # [A1 기존 코드] rot_vecs = self.rotation_vecs[reference_segments[i][0]+mid_point:reference_segments[i][1]+mid_point]
            # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
            rot_vecs = self.rotation_vecs[reference_segments[i][0]:reference_segments[i][1]+1]
            reference_rot_vecs = np.append(reference_rot_vecs, rot_vecs, axis=0)

        # reference 도메인의 segment들의 회전 벡터들의 평균 
        reference_mean = np.mean(reference_rot_vecs, axis=0)

        # reference 도메인의 segment들의 회전 벡터들의 편차 
        reference_centered_vecs = reference_rot_vecs - reference_mean # reference 도메인의 segment들의 회전 벡터들 - 평균 

        # reference 도메인의 segment들의 회전 벡터들의 공분산 행렬 
        reference_covar = np.cov(reference_centered_vecs.T)
        # reference 도메인의 segment들의 회전 벡터들의 역공분산 행렬 
        reference_inv_covar = np.linalg.inv(reference_covar)

        # Calculate moving domain statistics
        moving_segments = moving_domain.segments # 동적 도메인의 segment들 
        # 동적 도메인의 segment들의 회전 벡터들 
        # [A1 기존 코드] moving_rot_vecs = self.rotation_vecs[moving_segments[0][0]+mid_point:moving_segments[0][1]+mid_point] # 동적 도메인의 첫 segment의 회전 벡터들
        # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
        moving_rot_vecs = self.rotation_vecs[moving_segments[0][0]:moving_segments[0][1]+1] # 동적 도메인의 첫 segment의 회전 벡터들 
        # 동적 도메인의 나머지 segment들의 회전 벡터들 
        for i in range(1, moving_segments.shape[0]):
            # [A1 기존 코드] rot_vecs = self.rotation_vecs[moving_segments[i][0]+mid_point:moving_segments[i][1]+mid_point]
            # [A1 수정] mid_point 오프셋 제거, 슬라이스에 segment 끝 잔기 포함(+1)
            rot_vecs = self.rotation_vecs[moving_segments[i][0]:moving_segments[i][1]+1]
            moving_rot_vecs = np.append(moving_rot_vecs, rot_vecs, axis=0)

        # 동적 도메인의 segment들의 회전 벡터들의 평균 
        moving_mean = np.mean(moving_rot_vecs, axis=0)

        # 동적 도메인의 segment들의 회전 벡터들의 편차 
        moving_centered_vecs = moving_rot_vecs - moving_mean # 동적 도메인의 segment들의 회전 벡터들 - 평균 

        # 동적 도메인의 segment들의 회전 벡터들의 공분산 행렬 
        moving_covar = np.cov(moving_centered_vecs.T)
        # 동적 도메인의 segment들의 회전 벡터들의 역공분산 행렬 
        moving_inv_covar = np.linalg.inv(moving_covar)
        
        # Find connecting segments between domains
        bend_res_set = set() # 계층적 굽힘 잔기들 목록 

        # 계층적 굽힘 잔기들 식별 
        # reference 도메인과 동적 도메인이 연결되는 경계 부분에서 시작해 안쪽으로 탐색
        # Get indices for boundary analysis
        moving_prev_indices = moving_segments[:, 0] - 1 # 동적 도메인 이전 잔기 index
        moving_next_indices = moving_segments[:, 1] + 1 # 동적 도메인 다음 잔기 index 
        ''' e.g., moving_segments = np.array([[51, 100],
                                              [161, 200]]) 이라면, 
                  moving_prev_indices = [50, 160]
                  moving_next_indices = [101, 201] '''

        # reference 도메인의 다음 잔기가 동적 도메인의 잔기인지 확인 (reference -> 동적)
        # Find reference segments that connect to moving domain
        ref_next_is_moving = np.isin(reference_segments[:, 1], moving_prev_indices) # reference 도메인의 잔기 끝 index = 동적 도메인의 이전 잔기 index
        ref_next_is_moving_ind = np.where(ref_next_is_moving)[0] # 동적 도메인 이전인 reference 도메인의 segment index
        ''' e.g., reference_segments = np.array([[0, 50],
                                                 [120, 160],
                                                 [220, 250]]) 이라면, 
                  ref_next_is_moving = [True, True, False]
                  ref_next_is_moving_ind = [0, 1] '''

        # reference 도메인의 이전 잔기가 동적 도메인의 잔기인지 확인 (reference <- 동적)
        ref_prev_is_moving = np.isin(reference_segments[:, 0], moving_next_indices) # reference 도메인의 잔기 시작 index = 동적 도메인의 다음 잔기 index
        ref_prev_is_moving_ind = np.where(ref_prev_is_moving)[0] # 동적 도메인 다음인 reference 도메인의 segment index 
        ''' e.g., reference_segments[:, 0] = [0, 120, 220]
                  ref_prev_is_moving = [False, False, False]
                  ref_prev_is_moving_ind = [] '''

        # 동적 도메인의 다음 잔기가 reference 도메인의 잔기인지 확인 (동적 -> reference)
        # Find moving segments that connect to reference domain
        moving_next_is_ref = np.isin(moving_next_indices, reference_segments[:, 0]) # 동적 도메인의 다음 잔기 index = reference 도메인의 잔기 시작 index
        moving_next_is_ref_ind = np.where(moving_next_is_ref)[0] # reference 도메인 이전인 동적 도메인의 segment index 
        ''' e.g., reference_segments[:, 0] = [0, 120, 220] 
                  moving_next_is_ref = [False, False] 
                  moving_next_is_ref_ind = [] '''
        
        # 동적 도메인의 이전 잔기가 reference 도메인의 잔기인지 확인 (동적 <- reference)
        moving_prev_is_ref = np.isin(moving_prev_indices, reference_segments[:, 1]) # 동적 도메인의 이전 잔기 index = reference 도메인의 잔기 끝 index 
        moving_prev_is_ref_ind = np.where(moving_prev_is_ref)[0] # reference 도메인 다음인 동적 도메인의 segment index
        ''' e.g., reference_segments[:, 1] = [50, 160, 250] 
                  moving_prev_is_ref = [True, True] 
                  moving_prev_is_ref_ind = [0, 1] '''

        # Analyze bending residues using the same 4-direction approach as original
        # 동적 도메인 이전인 reference 도메인의 segment (reference -> 동적)
        # 1. Go backwards through reference domain residues
        for segment_ind in ref_next_is_moving_ind:
            segment = reference_segments[segment_ind] # reference 도메인의 segment
            bend_res_set.add(segment[1]) # reference 도메인의 segment의 끝 index를 계층적 굽힘 잔기들 목록에 저장 
            for i in range(segment[1], segment[0] - 1, -1): # 끝 index부터 시작 index로 역순 탐색 
                # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - reference_mean # 편차 = 잔기의 회전 벡터들 - 평균
                # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                centered_vec = self.rotation_vecs[i] - reference_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                q_value = float(centered_vec @ reference_inv_covar @ centered_vec) # Q-value 
                
                # Q-value > 기준 인 경우 => reference 도메인의 segment의 index를 계층적 굽힘 잔기들 목록에 저장 
                if q_value > q_variance:
                    bend_res_set.add(i)
                # Q-value <= 기준 인 경우 => 탐색 종료
                else:
                    break

        # reference 도메인 다음인 동적 도메인의 segment (동적 <- reference)
        # 2. Go forwards through moving domain residues
        for segment_ind in moving_prev_is_ref_ind:
            segment = moving_segments[segment_ind] # 동적 도메인의 segment 
            bend_res_set.add(segment[0]) # 동적 도메인의 segment의 시작 index를 계층적 굽힘 잔기들 목록에 저장 
            for i in range(segment[0], segment[1] + 1): # 시작 index부터 끝 index로 순차 탐색
                # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - moving_mean # 편차 = 잔기의 회전 벡터들 - 평균
                # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                centered_vec = self.rotation_vecs[i] - moving_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                q_value = float(centered_vec @ moving_inv_covar @ centered_vec) # Q-value 

                # Q-value > 기준 인 경우 => 동적 도메인의 segment의 index를 계층적 굽힘 잔기들 목록에 저장 
                if q_value > q_variance:
                    bend_res_set.add(i)
                # Q-value <= 기준 인 경우 => 탐색 종료
                else:
                    break

        # 동적 도메인 다음인 reference 도메인의 segment (reference <- 동적)
        # 3. Go forwards through reference domain residues
        for segment_ind in ref_prev_is_moving_ind:
            segment = reference_segments[segment_ind] # reference 도메인의 segment 
            bend_res_set.add(segment[0]) # reference 도메인의 segment의 시작 index를 계층적 굽힘 잔기들 목록에 저장 
            for i in range(segment[0], segment[1] + 1):  # 시작 index부터 끝 index로 순차 탐색 
                # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - reference_mean # 편차 = 잔기의 회전 벡터들 - 평균
                # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                centered_vec = self.rotation_vecs[i] - reference_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                q_value = float(centered_vec @ reference_inv_covar @ centered_vec) # Q-value 

                 # Q-value > 기준 인 경우 => reference 도메인의 segment의 index를 계층적 굽힘 잔기들 목록에 저장 
                if q_value > q_variance:
                    bend_res_set.add(i)
                # Q-value <= 기준 인 경우 => 탐색 종료
                else:
                    break

        # reference 도메인 이전인 동적 도메인의 segment (동적 -> reference)
        # 4. Go backwards through moving domain residues
        for segment_ind in moving_next_is_ref_ind:
            segment = moving_segments[segment_ind] # 동적 도메인의 segment 
            bend_res_set.add(segment[1]) # 동적 도메인의 segment의 끝 index를 계층적 굽힘 잔기들 목록에 저장
            for i in range(segment[1], segment[0] - 1, -1): # 끝 index부터 시작 index로 역순 탐색 
                # [A1 기존 코드] centered_vec = self.rotation_vecs[i+mid_point] - moving_mean # 편차 = 잔기의 회전 벡터들 - 평균
                # [A1 수정] mid_point 오프셋 제거 (rotation_vecs[i]가 i번째 window/segment index와 대응)
                centered_vec = self.rotation_vecs[i] - moving_mean # 편차 = 잔기의 회전 벡터들 - 평균 
                q_value = float(centered_vec @ moving_inv_covar @ centered_vec) # Q-value 

                # Q-value > 기준 인 경우 => 동적 도메인의 segment의 index를 계층적 굽힘 잔기들 목록에 저장 
                if q_value > q_variance:
                    bend_res_set.add(i)
                # Q-value <= 기준 인 경우 => 탐색 종료
                else:
                    break
        
        # Convert to sorted list
        bend_res_list = sorted(list(bend_res_set))
        return bend_res_list

# [C3 기존 코드] 모듈 최상위에 있어서 import만 해도 command.txt를 읽고 분석 전체가 실행됨
# files_dict = FileMngr.read_command_file()
# # Read param file to get parameters ( window size, domain size, ratio, etc. )
# param_dict = FileMngr.read_param_file()
# # Initialise Engine object
# engine = Engine(input_path=files_dict["input_path"], output_path=files_dict["output_path"],
#                 pdb_1=files_dict["filename1"], chain_1=files_dict["chain1id"],
#                 pdb_2=files_dict["filename2"], chain_2=files_dict["chain2id"],
#                 k_means_n_init=param_dict["k_means_n_init"], k_means_max_iter=param_dict["k_means_max_iter"],
#                 window=param_dict["window"], domain=param_dict["domain"],
#                 ratio=param_dict["ratio"], atoms=param_dict["atoms"])
# # Run the Engine
# engine.run()

# [C3 수정] 실행 코드를 main() 함수로 감싸고 __main__ 가드 아래에서만 호출
#           → import 시에는 아무것도 실행되지 않고, 외부 툴은 Engine을 직접 만들어 쓰거나 main()을 호출하면 됨
def main():
    files_dict = FileMngr.read_command_file()
    # Read param file to get parameters ( window size, domain size, ratio, etc. )
    param_dict = FileMngr.read_param_file()
    # Initialise Engine object
    engine = Engine(input_path=files_dict["input_path"], output_path=files_dict["output_path"],
                    pdb_1=files_dict["filename1"], chain_1=files_dict["chain1id"],
                    pdb_2=files_dict["filename2"], chain_2=files_dict["chain2id"],
                    k_means_n_init=param_dict["k_means_n_init"], k_means_max_iter=param_dict["k_means_max_iter"],
                    window=param_dict["window"], domain=param_dict["domain"],
                    ratio=param_dict["ratio"], atoms=param_dict["atoms"])
    # Run the Engine
    engine.run()
    return engine


if __name__ == "__main__":
    main()


