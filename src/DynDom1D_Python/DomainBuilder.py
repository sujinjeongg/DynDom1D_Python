''' 클러스터에 속한 segment들이 3차원 공간에서도 실제로 연결되어 있는지를 확인하고 최종적으로 도메인을 구성 
    Clusterer.py - 국소 회전 벡터를 기반으로 잔기들을 클러스터링
    DomainBuilder.py - 클러스터 내부의 공간적 연결성을 분석하고 도메인 구성
    Domain.py - 도메인 객체 정의(초기화, 도메인에 잔기 segment 추가, 도메인의 잔기 개수 계산) '''

import gemmi
import numpy as np
from sklearn.neighbors import KDTree
# [C3 기존 코드] from Domain import Domain
# [C3 수정] 다른 프로그램이 DynDom1D_Python 패키지로 불러올 때는 상대 import(from . import ...),
#           python main.py로 직접 실행할 때는 기존처럼 파일 이름만 쓰는 import 사용
if __package__:
    from .Domain import Domain
else:
    from Domain import Domain

# 도메인 구성 함수 
def domain_builder(protein_1, protein_2, segments_dict: dict, min_domain: int):
    """
    Builds the domains from each cluster in both protein chains.
    A Binary Connection Matrix is first created in each cluster that determines which segments of the chain are
    connected with another segment in the same cluster.
    :return: List of Domain objects
    """
    # 변수 초기화 
    domains_1 = [] # 단백질 1의 도메인들
    domains_2 = [] # 단백질 2의 도메인들
    break_cluster = False # 클러스터링을 중단해야 하는지 여부 
    protein_1_slide_win_res = protein_1.get_slide_window_residues() # 단백질 1의 sliding window 잔기
    protein_2_slide_win_res = protein_2.get_slide_window_residues() # 단백질 2의 sliding window 잔기 

    # 클러스터들을 순회 
    # For each cluster and their segments
    for cluster, cluster_segments in segments_dict.items():
        # https://journals.iucr.org/paper?buy=yes&cnor=jn0027&showscheme=yes&sing=yes
        # Create a binary connection matrix for both proteins from the cluster segments
        bin_mat_1 = create_bin_conn_mat(protein_1_slide_win_res, cluster_segments) # 단백질 1의 binary connection matrix 
        bin_mat_2 = create_bin_conn_mat(protein_2_slide_win_res, cluster_segments) # 단백질 2의 binary connection matrix 

        # 연결된 segment들끼리 그룹화하여 binary connection matrix 축소 
        # List of Numpy arrays of the binary connection matrix after reduction
        reduced_mat_1 = row_reduction(bin_mat_1)  
        reduced_mat_2 = row_reduction(bin_mat_2) 

        # 연결된 segment 그룹을 도메인 객체로 생성 
        domains_1, contains_valid_domains_1 = create_cluster_domains(cluster_segments=cluster_segments,
                                                                     domains=domains_1, reduced_mat=reduced_mat_1,
                                                                     min_domain_size=min_domain, cluster_id=cluster)
        domains_2, contains_valid_domains_2 = create_cluster_domains(cluster_segments=cluster_segments,
                                                                     domains=domains_2, reduced_mat=reduced_mat_2,
                                                                     min_domain_size=min_domain, cluster_id=cluster)

        # 단백질 1, 2 도메인들 모두 잔기 개수의 최소 기준을 충족하지 못하는 경우 => 클러스터링 중단 
        # If both proteins do not have at least one domain with the minimum number of residues for the cluster,
        # the condition is not met
        if not (contains_valid_domains_1 or contains_valid_domains_2):
            break_cluster = True
            return domains_1, break_cluster

    # 잔기 개수가 최소 기준을 충족하지 못하는 도메인들을 다른 도메인에 병합 
    # For any domain that does not meet the minimum number of residues, take the segments of the tiny domain and put them
    # into a domain that is larger.
    while True:
        small_domain = None
        # 단백질 1의 도메인들을 순회
        for domain in domains_1:
            # 도메인의 잔기 개수가 최소 기준을 충족하지 못하는 경우 
            if domain.num_residues < min_domain:
                small_domain = domain
                break
        if small_domain is None:
            break
        domains_1 = join_domains(small_domain, domains_1) # 다른 도메인에 병합 

    return domains_1, break_cluster

# binary connection matrix 생성 함수 
def create_bin_conn_mat(residues: list, segments: np.array):
    """
    Creates a binary connection matrix that determines which segments are connected with each other.
    :param residues:    List of gemmi.Residue objects from the slide window
    :param segments:    Numpy array of arrays [s, e], where s and e are the indexes where the segment starts and end in the
                        residues list respectively
    :return bin_conn_mat: A matrix of size NxN where N is the length of the segments array
    """
    # 변수 초기화 
    # Binary connection matrix that stores which segments are connected
    bin_conn_mat = np.zeros((segments.shape[0], segments.shape[0]), dtype=int) # segment 개수 x segment 개수 크기의 행렬 # segment i 와 segment j 의 연결 여부를 저장
    curr_segment = 0

    # segment들을 순회 
    # Go through each segment.
    while curr_segment < segments.shape[0]:
        # 변수 초기화 
        # Get the start and end indices of the residues in the current segment
        curr_segment_start_index = segments[curr_segment][0] # segment의 시작 index 
        curr_segment_end_index = segments[curr_segment][1] + 1 # segment의 끝 index + 1

        # segment와 다른 segment의 연결 여부 
        # Check whether current residues segment is connected with any other residues segment
        for s in range(segments.shape[0]):
            # 자기 자신인 경우 => 연결 (1) 
            # No need to check distances between identical segments.
            if curr_segment == s:
                bin_conn_mat[curr_segment][s] = 1
                continue

            # 다른 segment의 시작, 끝 index 
            # Get the start and end indices of the segment to be checked
            checked_segment_start_index = segments[s][0] # 다른 segment의 시작 index 
            checked_segment_end_index = segments[s][1] + 1 # 다른 segment의 끝 index + 1

            # 다른 segment의 원자 좌표들 
            ''' e.g., 다른 segment에 10개의 잔기가 있고 잔기마다 평균 8개의 원자가 있다면 약 80개의 좌표 '''
            # Get coordinates of all atoms from every residue in the to-be-checked segment
            checked_segment_atoms_coordinates = get_segment_atoms_coordinates(residues, checked_segment_start_index, checked_segment_end_index)
            
            # segment의 잔기들을 순회 
            # Checks the distances between the segments using all the atoms
            for r in range(curr_segment_start_index, curr_segment_end_index):
                # Get the coordinates of all atoms in one residue of the current segment
                residue_atoms_coordinates, has_side_chain = get_residue_atoms_coordinates(residues[r]) # 잔기의 원자 좌표들, side chain 존재 여부
                
                # segment의 잔기의 원자들과 다른 segment들의 원자들 사이에 충분히 가까운 원자 쌍이 존재하는지 여부
                # Check if the atoms are close to any of the atoms of the to-be-checked segment
                is_connected = check_connection_between_atoms(residue_atoms_coordinates, checked_segment_atoms_coordinates,
                                                              has_side_chain)
                
                # 충분히 가까운 원자 쌍이 존재하는 경우 => 양쪽 연결 기록 (1)
                # If atoms are close enough, the segments are connected.
                if is_connected:
                    bin_conn_mat[curr_segment][s] = 1 
                    bin_conn_mat[s][curr_segment] = 1 
                    break
        curr_segment += 1
    return bin_conn_mat

# binary connection matrix를 기반으로 서로 연결된 segment들을 하나의 그룹으로 묶는 함수 
''' e.g., matrix = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 1]]) 
          0번, 2번, 3번 segment가 연결되어 있다고 가정할 때, 
          3번 행과 2번 행을 OR 연산하면,
          [1, 0, 1, 1] OR [0, 0, 1, 1] => [1, 0, 1, 1] 
          여기에 0번 행까지 OR 연산하면, 결과는 동일하게 
          [1, 0, 1, 1] OR [1, 0, 0, 1] => [1, 0, 1, 1] 
          => [0, 2, 3] 0번, 2번, 3번 행이 하나의 그룹으로 묶임 '''
def row_reduction(matrix):
    """
    Performs row reduction on the binary connection matrix to obtain the groups of connected segments. The method uses
    the OR-wise logical operation between the rows containing connections, represented by 1.
    :param matrix: NxN Numpy array
    :return: A list of Numpy arrays containing indices indicating the location of the segments in the cluster.
             If there are 5 segments in the cluster, Segment index = [0, 1, 2, 3, 4], and the segments connected with
             each other are (0, 3), (1), and (2, 4). The list will be returned as [array([0, 3]), array([1]), array([2, 4])]
    """
    # 변수 초기화 
    rows = matrix.shape[0]
    # This list will store Numpy arrays each containing groups of indices of the segments. These groups correspond to
    # segments connected with each other
    connections_list: list = []

    # binary connection matrix의 행들을 역순으로 순회 
    # Go through each row sequentially starting from the row with the highest index to the lowest index
    for m in range(rows-1, -1, -1):
        # The current row will be used to perform OR-wise operations on other rows
        or_wise_result = matrix[m] # m 행 (복사 X, 참조 O)

        # 현재 행보다 작거나 같은 index를 역순으로 순회 
        # Go through each index (column) sequentially starting from the current row number to the lowest index
        for n in range(m, -1, -1):
            # 현재 행(m)과 연결되어 있는 행(n)인 경우 
            # OR-wise operations must only be done between rows where the location (m, n) in the matrix is 1
            if matrix[m][n] == 1:
                # Obtain the array at row n
                list_to_or_wise = matrix[n] # n 행 

                # m 행과 n 행의 OR 연산 
                # Perform OR wise logical operation between the 2 arrays
                or_wise_result |= list_to_or_wise

                # m 행과 연결되어 있는 행들 index 저장 
                # Returns tuple (a, b) where a is the list of indices of or_wise_result where the element is 1.
                # b is empty.
                results = np.where(or_wise_result == 1) # m 행과 연결되어 있는 행들 index 
                indices_array = results[0] # m 행과 연결되어 있는 행들 index 배열 
                ''' or_wise_result = [1, 0, 1, 1] 이라면,
                    indices_array = [0, 2, 3] '''

                # 새로 찾은 연결 그룹이 기존에 저장된 그룹과 겹치는게 있으면 합침 
                ''' e.g., 기존 그룹 connections_list = np.array([0, 2]) 
                          새로 찾은 그룹 indices_array = np.array([0, 2, 3]) 이라면, 
                          [0, 2, 3] 으로 합침 ''' 
                # ind = [i for i in range(len(connections_list)) if any(np.isin(indices_array, connections_list[i]))]
                # This is the multi-lined equivalent. Explanation is shown below.
                ind = [] 
                # 기존에 저장된 그룹들을 순회 
                # Go through the connections_list. The first run will always be skipped since connections_list is
                # empty.
                for c in range(len(connections_list)):
                    # 새로 찾은 연결 그룹의 행이 기존에 저장된 그룹과 겹치는게 있는 경우 => 기존에 저장된 그룹 내 index 저장 
                    # Checks if any values in indices_array exists in the Numpy array of connections_list at index c.
                    if any(np.isin(indices_array, connections_list[c])): 
                        # If yes, append the index to ind
                        ind.append(c) # 기존에 저장된 그룹 내 index 저장 
                # 새로 찾은 연결 그룹의 행이 기존에 저장된 그룹과 겹치는게 있는 경우 => 합치고 중복 제거 
                # If ind is not empty
                if len(ind) > 0:
                    # [A3 기존 코드] 겹치는 기존 그룹이 여러 개여도 ind[0] 하나에만 합치고 나머지 그룹은 그대로 남김
                    #               → e.g., 한 segment가 두 그룹(도메인)에 중복 배정됨 ([[0,1,2,3,4],[0,3]], 정답 [[0,1,2,3,4]])
                    # # Get the Numpy array at index c of connections_list and append the indices_array to it.
                    # temp = np.append(connections_list[ind[0]], indices_array) # 기존에 저장된 그룹에 새로 찾은 연결 그룹을 합침
                    # # Get the unique values from temp and set it as the new values for connections_list at index c
                    # connections_list[ind[0]] = np.unique(temp, return_counts=False) # 배열에서 중복 제거
                    # [A3 수정] 겹치는 기존 그룹(ind)을 모두 새 연결 그룹과 합쳐 ind[0]에 저장하고, 나머지 그룹은 리스트에서 삭제
                    temp = np.concatenate([connections_list[c] for c in ind] + [indices_array]) # 겹치는 기존 그룹들 + 새로 찾은 연결 그룹
                    connections_list[ind[0]] = np.unique(temp) # 배열에서 중복 제거
                    # 뒤에서부터 삭제해야 앞쪽 index가 밀리지 않음
                    for c in reversed(ind[1:]):
                        del connections_list[c]
                # 새로 찾은 연결 그룹의 행이 기존에 저장된 그룹과 겹치는게 없는 경우 => 추가 
                # For the first run (connections_list is empty), just add the first row to the list.
                else:
                    connections_list.append(indices_array) # 기존에 저장된 그룹에 새로 찾은 연결 그룹을 추가 

    return connections_list

# row_reduction()에서 얻은 연결 그룹을 실제 도메인 객체로 생성하는 함수 
def create_cluster_domains(cluster_segments: list, domains: list, reduced_mat: list, min_domain_size: int,
                           cluster_id: int):
    """
    Create domains based on the reduced binary connection matrix
    :param cluster_segments: The segments of the protein chain for the cluster
    :param domains: The list of Domain objects
    :param reduced_mat: The reduced binary connection matrix from connected set algorithm
    :param min_domain_size: Minimum number of residues for a domain
    :param cluster_id:
    :return:
    """
    # 변수 초기화 
    # Create a copy of the Domain list
    new_domains = domains # 도메인 목록 (복사 X, 참조 O)
    contains_valid_domains = False # 

    # 연결 그룹에서 하나의 도메인이라도 잔기 개수의 최소 기준을 충족하면 유효한 도메인이 있다고 기록, 모든 도메인 객체를 도메인 목록에 추가
    # 연결 그룹들을 순회 
    # For each row in the reduction matrix
    for rows in range(len(reduced_mat)): # 연결 그룹 
        # Get the segment from the cluster
        segments = np.array([cluster_segments[r] for r in reduced_mat[rows]]) # 연결 그룹 내 segment들 
        ''' e.g., cluster_segments = np.array([ [0, 20], [80, 100], [120, 150] ]) reduced_mat = [ np.array([0, 1]), np.array([2]) ] 이라면, 
                  첫 번째 그룹 segments = np.array([ [0, 20], [80, 100] ])
                  두 번째 그룹 segments = np.array([ [120, 150] ]) '''

        # 도메인 객체 생성 
        # Create a Domain object
        domain = Domain(cluster_id, len(domains), segments) 

        # 하나의 도메인이라도 잔기 개수의 최소 기준을 충족하는 경우 => 유효한 도메인이 있다고 기록 (True)
        # Checks if at least one domain size meets the minimum number of residues
        if domain.num_residues >= min_domain_size:
            contains_valid_domains = True
        new_domains.append(domain) # 잔기 개수와 상관없이 모든 도메인 객체를 도메인 목록에 추가 
    
    return new_domains, contains_valid_domains

# 잔기 개수가 최소 기준을 충족하지 못하는 도메인들을 다른 도메인에 병합하는 함수 
def join_domains(tiny_domain: Domain, domains: list):
    """
    Takes the tiny domain's (smaller than minimum domain size) segments and absorbs it into another domain.
    :param tiny_domain: Domain that is smaller than minimum domain size
    :param domains: List of Domain objects
    :return new_domains: Updated List of Domain objects
    """
    tiny_domain_segments = tiny_domain.segments # 작은 도메인 내 segment들 # 작은 도메인: 잔기 개수가 최소 기준을 충족하지 못하는 도메인 

    # 작은 도메인 내 segment들을 순회 
    # Goes through each segment of the tiny domain
    for ts in range(tiny_domain_segments.shape[0]): # segment 
        # First obtain the indices of the previous and next residues connected to the segments
        prev_connecting_index = tiny_domain_segments[ts][0] - 1 # segment의 시작 index 바로 앞 index 
        next_connecting_index = tiny_domain_segments[ts][1] + 1 # segment의 끝 index 바로 뒤 index 
        ''' e.g., [30, 35] 이라면, prev_connecting_index = 29, next_connecting_index = 36 '''

        # segment의 시작 index 바로 앞 index = -1 인 경우
        # If the previous index of the segment is -1, it means the segment is at the tail end of the protein chain.
        if prev_connecting_index == -1:
            for curr_d in domains:
                if next_connecting_index in curr_d.segments: # segment의 끝 index 바로 뒤 index가 다른 도메인에 포함되어 있는 경우 
                    curr_d.add_segment(tiny_domain_segments[ts], add_at_left_side=True) # 다른 도메인의 왼쪽에 작은 도메인의 segment를 추가 
                    break
            continue

        # 도메인들을 순회 
        # Going through the other domains
        for d in range(len(domains)): # 도메인 
            # 작은 도메인과 같은 클러스터에 속한 도메인이거나 작은 도메인 자신인 경우 => 무시 
            # Ignore any domains that are from the same cluster as the tiny domain. Ignore the identical domain as well.
            if domains[d].cluster_id == tiny_domain.cluster_id or domains[d].domain_id == tiny_domain.domain_id:
                continue

            # 작은 도메인의 segment의 시작 index 바로 앞 index가 도메인의 segment에 포함되어 있는 경우 
            if prev_connecting_index in domains[d].segments:
                domains[d].add_segment(tiny_domain_segments[ts]) # 도메인에 작은 도메인의 segment를 추가 
                break

    # 작은 도메인 제거, 도메인 목록 업데이트 
    # 변수 초기화 
    new_domains = []
    domain_count = 0
    # 도메인들을 순회 
    # Remove the tiny domains and reset the domain IDs
    for domain in domains: # 도메인 
        # 작은 도메인 자신인 경우 => 무시 
        if domain.domain_id == tiny_domain.domain_id:
            continue

        domain.domain_id = domain_count # 도메인 id 
        new_domains.append(domain) # 도메인 목록에 추가 
        domain_count += 1

    return new_domains

# 도메인 삭제 함수 (여기서는 호출되지 않는 함수)
def remove_domains(domains: list, domains_to_remove: list):
    """
    Removes domains that smaller than minimum domain size
    :param domains: List of Domains
    :param domains_to_remove: IDs of the to-be-removed domains in the list
    :return: new_domains
    """
    # 변수 초기화 
    new_domains = [] # 업데이트된 도메인 목록 
    domains_added = 0 # 도메인 id

    # 도메인들 id를 순회 
    for d in range(len(domains)): # 도메인 id 
        if domains[d].domain_id in domains_to_remove: # 도메인 id가 삭제할 도메인 목록에 속해 있는 경우 => 무시 
            continue
        domains[d].domain_id = domains_added # 도메인 id
        new_domains.append(domains[d]) # 도메인 목록에 추가 
        domains_added += 1

    return new_domains

# 잔기 segment의 원자 좌표 추출 함수 
def get_segment_atoms_coordinates(residues: list, start_index, end_index):
    """
    Gets the residues' atom coordinates
    :param residues: List of gemmi.Residue objects
    :param start_index:
    :param end_index:
    :return:
    """
    # 변수 초기화 
    pos = [] # 원자 좌표 목록 

    # segment의 index들을 순회 
    for i in range(start_index, end_index): # segment의 index 
        for a in residues[i]: # 잔기의 원자 
            pos.append(a.pos.tolist()) # 원자 좌표를 원자 좌표 목록에 추가 
    atoms_pos = np.asarray(pos) # numpy 배열로 변환 
    return atoms_pos

# 잔기의 모든 원자 좌표 추출 함수 
# side chain 존재 여부 반환 
def get_residue_atoms_coordinates(residue: gemmi.Residue):
    """
    Get coordinates of all atoms of given residue and checks whether residue contains side chains (Residues
    containing more than just N, CA, C, and O).
    :param residue: A gemmi.Residue object
    :return:
    """
    # 변수 초기화 
    side_chain = False # side chain 존재 여부 

    # 잔기의 원자들을 순회 
    # If residue has more than 4 atoms, we can assume that there are side chains
    for atom in residue: # 원자 
        if atom.name not in ["N", "CA", "C", "O"]: # 원자가 N, CA, C, O 가 아닌 경우 => side chain 
            side_chain = True
            break
    atoms_pos = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in residue]) # 원자 좌표들을 배열에 저장 
    return atoms_pos, side_chain

# 잔기의 원자들과 segment의 원자들 사이에 충분히 가까운 원자 쌍이 존재하는지 여부 반환 함수 
def check_connection_between_atoms(residue_atoms: np.array, segment_atoms: np.array, side_chain=False):
    """
    Checks if any atoms of a residue are close to a segment
    :param residue_atoms:
    :param segment_atoms:
    :param side_chain:
    :return:
    """
    dist_criteria = 4 if side_chain else 10 # side chain이 있는 잔기는 4Å, 없는 잔기는 10Å를 기준으로 두 원자 집합의 근접성을 판단
    kdt = KDTree(segment_atoms, metric="euclidean") # KDTree 생성 # 유클리드 거리 기반 (README 부연 설명 참고)
    count = kdt.query_radius(residue_atoms, r=dist_criteria, count_only=True) # 잔기의 원자들을 KDTree에 검색 
                                                                              # 원자별로 segment의 원자들과 설정된 거리 반경 안에 몇 개가 있는지 계산
    ''' e.g., 거리 기준이 4Å이고 현재 잔기의 원자가 3개라면, 
              count = [2, 0, 3] 이라면, 
              - 잔기의 첫 번째 원자: 반경 4Å 안에 segment의 원자가 2개 존재
              - 잔기의 두 번째 원자: 가까운 원자가 없음
              - 잔기의 세 번째 원자: 반경 4Å 안에 segment의 원자가 3개 존재 '''
    
    return True if any(c > 0 for c in count) else False # 잔기의 원자들 중 하나라도 segment의 원자 중 하나와 가깝다면 True 

