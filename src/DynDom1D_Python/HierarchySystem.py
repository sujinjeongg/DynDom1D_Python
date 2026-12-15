''' 계층 객체 정의 - 도메인 연결 그래프 생성, 계층 생성, 분석할 도메인 쌍 생성 => Clusterer.py 에서 사용
    
    모든 도메인이 하나의 기준 도메인에 직접 연결되는 것은 아닐 수 있으므로 계층적 방식을 도입 
    e.g., - Domain 0은 기준 도메인
          - Domain 1은 Domain 0을 기준으로 움직임
          - Domain 2는 Domain 1을 기준으로 움직임
          이런 구조라면 Domain 2를 Domain 0과 직접 비교하는 것보다 Domain 1과 비교하는 것이 더 적절할 수 있음 
    
    1. 도메인 연결 그래프를 생성한다. (연결: 서열 상 두 도메인의 segment가 맞닿아 있는 상태)
    2. 연결된 도메인이 가장 많은 도메인을 찾는다.
    3. 연결 수가 같다면 잔기 수가 많은 도메인을 우선한다.
    4. 결정된 순서에 따라 최상위 계층 도메인을 지정한다. (global reference 도메인)
    5. 분석할 도메인 쌍을 생성한다. ([(동적 도메인, reference 도메인), ..])
'''

import numpy as np
from copy import deepcopy

class HierarchicalDomainSystem:
    """
    Implements a Fortran DynDom-style hierarchical domain reference system
    where domains are processed in connectivity order and each serves as
    a local reference point for its analysis.
    """
    # 계층 객체 초기화 함수
    def __init__(self, domains):
        self.domains = domains # 도메인 목록 
        self.domain_hierarchy = [] # 도메인의 계층적 순서 
        self.reference_mapping = {}

    # 도메인 연결 그래프 생성 함수 
    def build_connectivity_graph(self):
        """
        Build connectivity graph showing which domains are directly connected
        """
        # 변수 초기화 
        connectivity = {} # key: 도메인 id, value: 연결된 도메인 id 
        for domain in self.domains:
            connectivity[domain.domain_id] = []

        # 모든 도메인 쌍들의 연결 여부 확인 
        # Check connectivity between all domain pairs
        for i, domain_a in enumerate(self.domains): 
            for j, domain_b in enumerate(self.domains):
                if i == j: # 자기 자신 도메인인 경우 => 무시 
                    continue

                # 두 도메인이 연결되어 있는 경우 => 연결 여부 딕셔너리에 도메인 id 추가 
                if self.are_domains_connected(domain_a, domain_b):
                    connectivity[domain_a.domain_id].append(domain_b.domain_id)
                    
        return connectivity

    # 두 도메인의 연결 여부 확인 함수 
    def are_domains_connected(self, domain_a, domain_b):
        """
        Check if two domains are directly connected (adjacent in sequence)
        """
        # 두 도메인의 모든 segment들을 순회 
        # Get all segment boundaries for both domains
        for seg_a in domain_a.segments: # 도메인 a의 segment 
            for seg_b in domain_b.segments: # 도메인 b의 segment 
                # 도메인 a의 segment의 끝 index 바로 뒤 index = 도메인 b의 segment의 시작 index 이거나, 도메인 b의 segment의 끝 index 바로 뒤 index = 도메인 a의 segment의 시작 index 인 경우 
                # Check if domains are adjacent (one segment ends where another begins)
                if seg_a[1] + 1 == seg_b[0] or seg_b[1] + 1 == seg_a[0]: 
                    return True # 연결되어 있음 (True)
        return False

    # 계층 생성 함수 
    # 최상위: 연결된 도메인 개수가 가장 많은 도메인 
    def create_hierarchical_ordering(self):
        """
        Create hierarchical domain ordering following Fortran DynDom logic
        FIXED: Better tie-breaking when domains have equal connectivity
        """
        # 변수 초기화 
        connectivity = self.build_connectivity_graph() # 도메인 연결 그래프 생성 
        remaining_domains = set(domain.domain_id for domain in self.domains) # 처리할 도메인 목록 집합 
        hierarchy = []

        # 처리할 도메인 목록 집합을 순회 
        while remaining_domains: # 모든 도메인들을 처리할 때까지 
            # Find domains with maximum connectivity among remaining domains
            max_connectivity = -1 # 최대 연결 개수 
            candidates = [] # 후보 도메인 목록 

            # 처리할 도메인 id들을 순회 
            for domain_id in remaining_domains: # 도메인 id 
                current_connections = [conn for conn in connectivity[domain_id] 
                                    if conn in remaining_domains]
                conn_count = len(current_connections)

                # 최대 연결 개수 업데이트 
                if conn_count > max_connectivity:
                    max_connectivity = conn_count
                    candidates = [domain_id] # 후보 도메인 목록에 저장 
                elif conn_count == max_connectivity: 
                    candidates.append(domain_id)

            # 최대 연결 개수를 가진 후보 도메인이 여러개인 경우 => 잔기 개수가 가장 많은 도메인으로 결정 
            # TIE-BREAKING: If multiple domains have same connectivity
            if len(candidates) > 1:                
                # Tie-breaker: Choose domain with most residues
                domain_sizes = {}
                # 후보 도메인들 id를 순회 
                for domain_id in candidates: # 후보 도메인 id 
                    domain = self.domains[domain_id]
                    domain_sizes[domain_id] = sum(domain.segments[:, 1] + 1 - domain.segments[:, 0]) # 후보 도메인들의 잔기 개수 
                
                most_connected_domain = max(candidates, key=lambda d: domain_sizes[d]) # 후보 도메인들 중 잔기 개수가 가장 많은 도메인 
            else:
                most_connected_domain = candidates[0]

            # 결정된 도메인을 계층에 추가 
            # Add to hierarchy
            hierarchy.append(most_connected_domain)

            # 처리할 도메인 목록에서 제거 
            # Remove this domain from remaining set
            remaining_domains.remove(most_connected_domain)

            # 처리할 도메인 id들을 순회 
            # Remove this domain from all other domains' connectivity lists
            for domain_id in remaining_domains: # 도메인 id
                if most_connected_domain in connectivity[domain_id]:
                    connectivity[domain_id].remove(most_connected_domain) # 도메인의 연결 목록에서 결정된 도메인을 제거 
            ''' e.g., 도메인의 연결 목록
                      D0: [D1]
                      D1: [D0, D2]
                      D2: [D1, D3]
                      D3: [D2] 에서 D1이 결정된 도메인이라면, 
                      D1을 제거 => 
                      D0: []
                      D2: [D3]
                      D3: [D2] '''

        # 최종 계층을 객체에 저장 
        self.domain_hierarchy = hierarchy
        return hierarchy

    # 분석할 도메인 쌍 생성 함수 
    # (동적 도메인, reference 도메인) 쌍 생성 
    def get_analysis_pairs(self):
        """
        Get list of (moving_domain, reference_domain) pairs for analysis
        """
        # 변수 초기화 
        # MUST create hierarchy first, then reference mapping
        hierarchy = self.create_hierarchical_ordering() # 계층 생성 
        reference_mapping = self.create_reference_mapping() # reference 도메인 목록
        analysis_pairs = [] # 분석할 도메인 쌍 목록 [(동적 도메인, reference 도메인), ..]

        # reference 도메인 목록을 순회 
        for domain_id, reference_list in reference_mapping.items(): # 동적 도메인, 동적 도메인의 reference 도메인들 
            if isinstance(reference_list, list): # 동적 도메인의 reference 도메인들이 배열 형태인 경우 => for문으로 추가 
                for reference_id in reference_list: # 동적 도메인의 reference 도메인들
                    if domain_id != reference_id:  # Skip self-references # 동적 도메인 != reference 도메인인 경우
                        analysis_pairs.append((domain_id, reference_id)) # 분석할 도메인 쌍 목록에 (동적 도메인, reference 도메인)을 추가
            else: # 동적 도메인의 reference 도메인들이 배열 형태가 아닌 단일 값인 경우 => 그냥 추가 
                # Handle case where reference_mapping still returns single values
                reference_id = reference_list
                if domain_id != reference_id:
                    analysis_pairs.append((domain_id, reference_id))
        ''' e.g., reference_mapping = {0: [0],
                                       1: [0],
                                       2: [0, 1],
                                       3: [2]} 이라면, 
                  analysis_pairs = [(1, 0),
                                    (2, 0),
                                    (2, 1),
                                    (3, 2)] '''
        return analysis_pairs

    # reference 도메인 목록 생성 함수 
    def create_reference_mapping(self):
        """
        Create mapping - small domains analyzed relative to larger connected domains
        BUT respect the global reference constraint
        """
        # 변수 초기화 
        # Make sure hierarchy exists
        if not self.domain_hierarchy:# 계층이 존재하지 않는 경우
            self.create_hierarchical_ordering() # 계층 생성 
        connectivity = self.build_connectivity_graph() # 도메인 연결 그래프 생성 
        self.reference_mapping = {} # reference 도메인 목록 
        # Get global reference from hierarchy
        global_reference_id = self.domain_hierarchy[0] # global reference 도메인 = 최상위 계층 도메인 
        # Get domain sizes
        domain_sizes = {} # 도메인들의 잔기 개수 목록 
        for domain in self.domains:
            domain_sizes[domain.domain_id] = domain.num_residues 

        # 도메인들을 순회 
        for domain in self.domains:
            domain_id = domain.domain_id # 도메인 

            # 도메인 = 최상위 계층 도메인인 경우 => 자기 자신을 reference 도메인으로 저장 # => 최상위 계층 도메인은 동적 도메인이 될 수 없음 
            if domain_id == global_reference_id:
                # Global reference is never a moving domain
                self.reference_mapping[domain_id] = [domain_id]  # Self-reference
                continue

            # 연결된 도메인들 중 reference 도메인 후보 찾기 
            # Find all connected domains that are larger OR are the global reference
            reference_candidates = [] # reference 도메인 후보 목록 
            for connected_id in connectivity[domain_id]: # 도메인과 연결된 도메인 
                if (domain_sizes[connected_id] > domain_sizes[domain_id] or # 연결된 도메인의 잔기 개수 > 도메인의 잔기 개수 이거나 
                    connected_id == global_reference_id): # 연결된 도메인 = 최상위 계층 도메인인 경우 
                    reference_candidates.append(connected_id) # reference 도메인 후보 목록에 추가 

            # reference 도메인 후보가 있는 경우 => reference 도메인 목록에 저장 
            # ONLY analyze if there are valid reference candidates
            if reference_candidates:
                self.reference_mapping[domain_id] = reference_candidates
            # reference 도메인 후보가 없는 경우 => 자기 자신을 reference 도메인 목록에 저장 # => 분석할 쌍을 생성하지 않게 됨 
            else:
                # Don't create any analysis pairs for this domain
                self.reference_mapping[domain_id] = [domain_id]  # Self-reference (no analysis)
        
        return self.reference_mapping
    