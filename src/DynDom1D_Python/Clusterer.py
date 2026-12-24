""" 두 개의 단백질 구조를 입력받아, 
두 구조 사이에서 나타나는 국소적인 회전 운동을 분석하고, 그 운동이 비슷한 잔기들을 하나의 그룹으로 묶어 도메인을 구분 """

# current_k 값을 증가시키면서 클러스터 수를 바꾸고, 매번 도메인을 다시 구성하고 검증. 
# 따라서 적절한 도메인 분할 결과를 찾을 때까지 반복하는 구조


from datetime import datetime
import math
import numpy as np
import gemmi
# [C3 기존 코드] import Protein
# [C3 기존 코드] import DomainBuilder as dom_build
# [C3 기존 코드] from Domain import Domain
from sklearn.cluster import KMeans
from itertools import groupby
from operator import itemgetter
# [C3 기존 코드] from clustering_logger import ClusteringLogger
# [C3 기존 코드] from HierarchySystem import HierarchicalDomainSystem
# [C3 수정] 다른 프로그램이 DynDom1D_Python 패키지로 불러올 때는 상대 import(from . import ...),
#           python main.py로 직접 실행할 때는 기존처럼 파일 이름만 쓰는 import 사용
if __package__:
    from . import Protein
    from . import DomainBuilder as dom_build
    from .Domain import Domain
    from .clustering_logger import ClusteringLogger
    from .HierarchySystem import HierarchicalDomainSystem
else:
    import Protein
    import DomainBuilder as dom_build
    from Domain import Domain
    from clustering_logger import ClusteringLogger
    from HierarchySystem import HierarchicalDomainSystem


class Clusterer:

    # 초기화 함수 
    def __init__(self, protein_1: Protein, protein_2: Protein, rotation_vectors: np.array, atoms_to_use, k_means_n_init=1,
             k_means_max_iter=500, window=5, domain=20, ratio=1.0, enable_logging=True, log_dir="clustering_logs"):
        self.protein_1: Protein = protein_1
        self.protein_2: Protein = protein_2
        self.k_means_n_init = k_means_n_init # 초기 중심점을 다르게 설정하여 몇 번 실행할지 
        self.k_means_max_iter = k_means_max_iter # 한 번 실행할 때 최대 몇 번 반복할지 
        self.window = window
        self.domain = domain
        self.ratio = ratio # 계산된 External/Internal Motion Ratio가 이 기준보다 낮으면 해당 도메인 구성을 거부 
        # We want a large enough k so that it doesn't get used. If it does manage to get used, good luck. 
        self.max_k = 40 # 최대 클러스터 개수 
        # Start with 2 clusters to do the clustering
        self.current_k = 2 # 최초 클러스터 개수 
        # The k value that is valid for domain building (Number of clusters)
        self.valid_k = 0 # 유효한 도메인을 찾았을 때의 클러스터 개수 
        # The list of atoms to be used
        self.atoms_to_use = atoms_to_use # 사용할 원자 e.g., N, Cα, C
        # The number of atoms used in each residue
        self.num_atoms = len(self.atoms_to_use) 
        # The rotation vectors of the sliding windows
        self.rotation_vectors: np.array = rotation_vectors # 각 Sliding Window에서 계산한 회전 벡터 
        # 결과 저장 
        # A dictionary containing valid clusters to be used for the domain calculation
        self.valid_clusters = {} # 최종적으로 유효하다고 판단한 클러스터 
        # The clustering result from KMeans
        self.k_means_results = None
        self.segments = {} # 클러스터별 연속된 잔기 구간 
        self.domains = [] # 도메인 객체들 
        # The domain ID number determining which domain will be the fixed point
        self.fixed_domain = None 
        self.clusterer_status = 1 # 클러스터링 진행 상태 
                                  # 1: max_k까지 끝난 상태 / 0: 유효 결과를 얻고 중단한 상태 / -1: 실패하여 window 크기를 +2 증가시켜 재시도해야 하는 상태 
        # This condition determines whether a k-value cluster is valid based on number of residues
        self.valid_cluster_found = False # 최소 크기를 충족하는 클러스터를 발견했는지 
        # This condition determines whether a valid cluster contains domains that have valid domain pair ratio
        self.valid_domains_found = False # 유효한 도메인을 발견했는지 
        # [A5 추가] 도메인 쌍별 ratio ((동적, reference) → ratio)
        self.pair_ratios = {}

        # 로그 활성화 유무 
        # MODIFIED: Only create logger if enabled, otherwise set to None (will be assigned externally)
        if enable_logging:
            protein_name = f"{protein_1.name}_{protein_1.chain_param}_{protein_2.name}_{protein_2.chain_param}"
            self.logger = ClusteringLogger(log_dir, protein_name)
        else:
            self.logger = None  # Will be assigned externally

    # 클러스터링 실행 함수 
    ''' 최초에는 모든 회전 벡터를 하나의 그룹으로 취급한다.
        K-means를 실행해 그룹을 2개로 나눈다.
        클러스터 결과를 연속된 잔기 구간으로 변환한다.
        각 구간을 이용해 도메인을 만든다.
        도메인 간 운동 비율을 검증한다.
        성공하면 결과를 저장한다.
        K를 1 증가시켜 더 세밀한 분할을 시도한다.
        더 이상 적절한 분할이 불가능하면 종료한다. '''
    def cluster(self):
        fails = 0 # 클러스터링 실패 횟수 
        # [A6 추가] 로그의 "Cluster too small" 문구에 실제 최소 도메인 크기가 찍히도록 로거에 전달
        if self.logger:
            self.logger.min_domain_size = self.domain
        clusters = {0: self.rotation_vectors} # 최초에는 모든 회전 벡터를 하나의 클러스터에 취급
        while self.current_k < self.max_k:
            # 클러스터 초기 중심점 계산 
            centroids = self.calc_cluster_centroids(clusters) ## 이전에 존재하는 클러스터를 바탕으로 다음 K-means 실행에 사용할 중심점을 계산
            # [B5 추가] 분산이 0이라 더 이상 분할할 수 없으면(None) while 루프를 빠져나감
            if centroids is None:
                print("All rotation vectors are identical (zero variance). Cannot split clusters further.")
                break

            # K-means 클러스터링 실행 
            # KMeans the rotation vectors to obtain k number of clusters of rotation vectors
            self.k_means_results, clusters = self.calc_k_means(centroids) # K-means 실행 # k_means_results: K-means 실행 결과 객체, clusters: 클러스터 id별 회전 벡터 배열 
            
            # 클러스터별 잔기 segment 추출 
            # Obtain the segments from the KMeans labels.
            # The segments' indices are from the slide windowed residues. So the first and last few indices are not included.
            temp_segments, cluster_residues_small = self.determine_segments() # K-means가 클러스터링한 라벨을 잔기 순서와 연결해 연속된 구간을 찾음 (서열상 떨어진 잔기들이 같은 클러스터에 포함될 수 있기 때문)
                                                                              # temp_segments: {클러스터 id: [[시작 index, 끝 index], ...]} , cluster_residues_small: 클러스터의 잔기 개수가 최소 기준보다 작은지 여부

            # 로그 변수 설정 
            # Prepare variables for logging
            temp_domains = None
            cluster_break = False
            ratios = None
            ratio_not_met = False
            decision = None
            reason = None
            print(f'\nWindow size: {self.window}, k: {self.current_k}, fails: {fails} ')

            # 잔기 수가 최소 기준보다 작은 클러스터가 존재하고, 이전 반복에서 유효한 도메인이 발견된 경우 => 클러스터링 종료 
            # If there is a cluster where its total residue is smaller than min domain size:
            if cluster_residues_small and self.valid_domains_found:
                # If there is a previous iteration where valid clusters and valid domain pair ratios are found, clustering can be halted
                print("Found cluster with number of residues smaller than minimum domain size. Clustering halted. ")
                print(f"Final clusterer to use: {self.valid_k}")

                # 클러스터링 종료 
                self.clusterer_status = 0

                # 로그 
                # Log this final attempt
                if self.logger:
                    self.logger.log_k_attempt(
                        k=self.current_k,
                        window_size=self.window,
                        domains=None,
                        cluster_segments=temp_segments,
                        cluster_residues_small=cluster_residues_small,
                        domain_build_failed=False,
                        ratios=None,
                        ratio_decision=None,
                        decision='halt_success',
                        reason=f'Cluster too small but previous valid solution exists (k={self.valid_k})'
                    )

                if self.logger:
                    self.logger.log_final_result(
                        final_k=self.valid_k if hasattr(self, 'valid_k') else None,
                        final_domains=self.domains if hasattr(self, 'domains') else None,
                        final_window=self.window,
                        clusterer_status=self.clusterer_status,
                        total_attempts=None
                    )
                return

            # 잔기 수가 최소 기준보다 작은 클러스터가 존재하고, 이전 반복에서 유효한 클러스터가 발견되지 않은 경우 => k 값을 증가시켜 클러스터링  
            if cluster_residues_small and not self.valid_cluster_found:
                # If there are no previous iterations where domains have been found yet, skip to the next k value
                print("Found cluster with number of residues smaller than minimum domain size. Going to next k value")
                self.current_k += 1 # k 값 +1 증가 
                fails += 1 # 클러스터링 실패 횟수 증가 

                # 로그 
                # Log this attempt
                if self.logger:
                    self.logger.log_k_attempt(
                        k=self.current_k - 1,
                        window_size=self.window,
                        domains=None,
                        cluster_segments=temp_segments,
                        cluster_residues_small=cluster_residues_small,
                        domain_build_failed=False,
                        ratios=None,
                        ratio_decision=None,
                        decision='reject_size_early',
                        reason=f'Cluster too small, no previous valid solutions (fails={fails})'
                    )

                # 클러스터링 실패 횟수가 5회 초과인 경우 => 클러스터링 종료, 로그에 window 크기 +2 증가 필요 기록 
                if fails > 5:
                    print("Too many fails. Increasing window size by 2")

                    # 클러스터링 종료 
                    self.clusterer_status = -1

                    # 로그 
                    # Log window size change
                    if self.logger:
                        self.logger.log_window_change(
                            old_window=self.window,
                            new_window=self.window + 2, # 로그 상의 window 크기 +2 증가 
                            reason=f'Too many consecutive failures ({fails})'
                        )

                    if self.logger:
                        self.logger.log_final_result(
                            final_k=None,
                            final_domains=None,
                            final_window=self.window,
                            clusterer_status=self.clusterer_status,
                            total_attempts=None
                        )
                    return
                continue

            # 잔기 수가 최소 기준보다 작은 클러스터가 존재하고, 이전 반복에서 유효한 클러스터가 발견된 경우 => 클러스터링 종료, 로그에 window 크기 +2 증가 필요 기록 
            if cluster_residues_small and self.valid_cluster_found:
                # If there was a previous iteration where a cluster had domains but the domain pair ratios are invalid,
                # reset the clustering but this time increase the window size by 2.
                print("Found cluster with number of residues smaller than minimum domain size. Valid cluster previously "
                    "found but no domains. Increasing window size by 2")

                # 클러스터링 종료 
                self.clusterer_status = -1

                # 로그 
                # Log this attempt
                if self.logger:
                    self.logger.log_k_attempt(
                        k=self.current_k,
                        window_size=self.window,
                        domains=None,
                        cluster_segments=temp_segments,
                        cluster_residues_small=cluster_residues_small,
                        domain_build_failed=False,
                        ratios=None,
                        ratio_decision=None,
                        decision='reject_size_restart',
                        reason='Cluster too small, had valid clusters before but no valid domains'
                    )

                if self.logger:
                    self.logger.log_window_change(
                        old_window=self.window,
                        new_window=self.window + 2,
                        reason='Valid clusters found before but no valid domains'
                    )
                
                # Log final result before returning
                if self.logger:
                    self.logger.log_final_result(
                        final_k=None,
                        final_domains=None,
                        final_window=self.window,
                        clusterer_status=self.clusterer_status,
                        total_attempts=None
                    )
                return

            # 도메인 구성 
            self.valid_cluster_found = True
            # Construct the domains from the clusters
            temp_domains, cluster_break = dom_build.domain_builder(self.protein_1, self.protein_2,
                                                                temp_segments, self.domain) # 도메인 구성 실행 
                                                                                            # temp_domains: 구성된 도메인 목록, cluster_break: 도메인 구성 실패 여부

            # 도메인 구성을 실패하고, 이전 반복에서 유효한 도메인이 발견된 경우 => 클러스터링 종료 
            if cluster_break and self.valid_domains_found:
                print("All domains found are smaller than minimum domain size. Clustering halted.")

                # 클러스터링 종료 
                self.clusterer_status = 0

                # 로그 
                # Log this attempt
                if self.logger:
                    self.logger.log_k_attempt(
                        k=self.current_k,
                        window_size=self.window,
                        domains=None,
                        cluster_segments=temp_segments,
                        cluster_residues_small=cluster_residues_small,
                        domain_build_failed=cluster_break,
                        ratios=None,
                        ratio_decision=None,
                        decision='halt_domain_build',
                        reason='Domain building failed but previous valid solution exists'
                    )

                if self.logger:
                    self.logger.log_final_result(
                        final_k=self.valid_k if hasattr(self, 'valid_k') else None,
                        final_domains=self.domains if hasattr(self, 'domains') else None,
                        final_window=self.window,
                        clusterer_status=self.clusterer_status,
                        total_attempts=None
                    )
                return
                
            # 도메인 구성을 실패하고, 이전 반복에서 유효한 도메인이 발견되지 않은 경우 => k 값을 증가시킴 
            elif cluster_break and not self.valid_domains_found:
                print("All domains in the cluster are less than minimum domain size. Increasing k by 1")
                self.current_k += 1 # k 값 +1 증가 
                
                # 로그 
                # Log this attempt
                if self.logger:
                    self.logger.log_k_attempt(
                        k=self.current_k - 1,
                        window_size=self.window,
                        domains=None,
                        cluster_segments=temp_segments,
                        cluster_residues_small=cluster_residues_small,
                        domain_build_failed=cluster_break,
                        ratios=None,
                        ratio_decision=None,
                        decision='reject_domain_build',
                        reason='Domain building failed - all domains too small after connectivity analysis'
                    )
                continue
              
            # 도메인 간 운동 관계가 타당한지 검증 
            # 단순히 회전 벡터가 비슷한 잔기들을 클러스터링하는 것을 넘어 실제 단백질 구조의 운동 특성을 검증 
            ratio_not_met = not self.check_ratios_hierarchical(temp_domains) # 계층적 도메인 운동 검증

            # 도메인 간 운동 관계가 타당하지 않은 경우 => k 값을 증가시킴  
            if ratio_not_met:
                self.current_k += 1 # k 값 +1 증가 

                # 로그 
                # Log this attempt
                if self.logger:
                    self.logger.log_k_attempt(
                        k=self.current_k - 1,
                        window_size=self.window,
                        domains=temp_domains,
                        cluster_segments=temp_segments,
                        cluster_residues_small=cluster_residues_small,
                        domain_build_failed=cluster_break,
                        ratios=None,  # Could collect ratios from hierarchical analysis if needed
                        ratio_decision='fail',
                        decision='reject_ratios',
                        reason='Hierarchical ratio validation failed'
                    )
                continue

            # 도메인 간 운동 관계가 타당한 경우 => 값들 저장 
            else:
                # The first time that a k value produces valid domains for all clusters, set it to true
                self.valid_k = self.current_k # 최종적으로 유효한 k 
                self.domains = temp_domains # 최종적으로 유효한 도메인들 
                
                # Store the hierarchical fixed domain (primary reference)
                self.fixed_domain = self.get_hierarchical_fixed_domain() # 고정 도메인 = 최상위 계층 도메인 
                
                self.segments = temp_segments # 최종적으로 유효한 잔기 segment들 
                self.valid_domains_found = True
                self.valid_clusters = clusters # 최종적으로 유효한 클러스터들 

                # 로그 
                # Log this successful attempt
                if self.logger:
                    avg_ratio = 0  # Could calculate from hierarchical analysis if needed
                    self.logger.log_k_attempt(
                        k=self.current_k,
                        window_size=self.window,
                        domains=temp_domains,
                        cluster_segments=temp_segments,
                        cluster_residues_small=cluster_residues_small,
                        domain_build_failed=cluster_break,
                        ratios=None,  # Could collect ratios from hierarchical analysis if needed
                        ratio_decision='pass',
                        decision='accept',
                        reason=f'Hierarchical analysis successful (domains: {len(temp_domains)})'
                    )
                    
            self.current_k += 1 # k 값 +1 증가 # 더 높은 k에서도 유효한 도메인이 나올 수 있으므로 계속 탐색 

        # 로그 
        # If we exit the while loop without returning, log the final result
        if self.logger:
            self.logger.log_final_result(
                final_k=self.valid_k if hasattr(self, 'valid_k') else None,
                final_domains=self.domains if hasattr(self, 'domains') else None,
                final_window=self.window,
                clusterer_status=self.clusterer_status,
                total_attempts=None
            )

    # 클러스터 초기 중심점 계산 함수 
    def calc_cluster_centroids(self, clusters: dict):
        """
        Find the initial cluster centroids before performing KMeans clustering.
        :param clusters: A dictionary of clusters with the cluster IDs being the key, and array of indices being the value.
        :return:
        """

        # 변수 초기화 
        # Stores the maximum variance
        max_var = 0 # 지금까지 발견한 최대 분산 
        # The dimension where the variance is largest (x, y, or z) -> (0, 1, or 2)
        dimension = None # 최대 분산이 발생한 차원 
        # The cluster ID with the largest variance
        max_var_cluster = None # 최대 분산을 가진 클러스터 id 
        # The list of centroids for each cluster
        centroids = [] # 클러스터들의 계산된 중심점들 

        # Each cluster
        for cluster in clusters:
            # Get the rotation vectors
            rotation_vectors: np.array = clusters[cluster]

            # 중심점 계산 
            # Calculate the average of the cluster's rotation vectors. This is the centroid and append it to the list.
            centroids.append(np.average(rotation_vectors, axis=0)) # 중심점 = 클러스터의 평균 회전 벡터 # axis=0: 각 열의 평균 
            ''' e.g., rotation_vectors = np.array([ [1, 2, 3],
                                                    [2, 3, 4],
                                                    [3, 4, 5] ]) 일 때, 평균 = C = (2,3,4) '''

            # 분산 계산 
            # Calculate the dimensional variance of the cluster's rotation vectors
            variances = np.var(rotation_vectors, axis=0) # 분산: 클러스터의 회전 벡터가 얼마나 퍼져 있는지 
            ''' e.g., rotation_vectors = np.array([ [1, 2, 3],
                                                    [2, 3, 4],
                                                    [3, 4, 5] ]) 일 때, 분산 = [0.6667, 0.6667, 0.6667] '''

            # 분산이 가장 큰 클러스터 
            # If any of the variances is greater than the current max variance,
            if np.max(variances) > max_var:
                # Replace the current max variance with the new one
                max_var = np.max(variances) # 가장 큰 분산 값 
                # Assign the cluster ID to the max variance cluster
                max_var_cluster = cluster # 가장 큰 분산 값이 있는 클러스터 
                # Get the dimension which has the highest variance
                dimension = np.argmax(variances) # 차원 # 0: X, 1: Y, 2: Z
            ''' e.g., Cluster	X 분산	Y 분산	Z 분산
                        0	    0.2	    0.5	    0.3
                        1	    0.8	    0.3	    0.4
                        2	    0.4	    0.6	    0.5 일 때, max_var = 0.8, max_var_cluster = 1, dimension = 0 '''

        # 분산이 가장 큰 클러스터의 중심점 제거 - 둘로 분할하기 위함 
        # [B5 추가] 모든 클러스터의 분산이 0이면(모든 회전 벡터가 동일하면) 'np.max(variances) > max_var(=0)'를 한 번도 만족하지 못해
        #          max_var_cluster가 None으로 남고, 아래 del centroids[None]에서 TypeError가 발생
        #          -> 더 이상 클러스터를 둘로 나눌 수 없으므로 None을 반환하여 호출부(cluster())에서 분할을 중단하도록 함
        if max_var_cluster is None:
            return None

        # Remove the centroid of the cluster with the highest variance. It will be replaced with 2 new centroids
        del centroids[max_var_cluster]

        # 분산이 가장 큰 클러스터를 둘로 분할 
        # The rotation vectors of the highest-variance cluster
        rot_vecs = clusters[max_var_cluster] # 분산이 가장 큰 클러스터의 회전 벡터 목록 
        # The average value of the rotation vectors of one dimension only (The dimension with the highest variance).
        avg_dim_val = np.average(rot_vecs[:, dimension]) # 분산이 가장 큰 차원의 회전 벡터 평균값  
        # Divide the rotation vectors using the average dimension value.
        below_avg_rot_vecs = rot_vecs[(rot_vecs[:, dimension] < avg_dim_val)] # 평균값 미만인 회전 벡터 목록 
        above_avg_rot_vecs = rot_vecs[(rot_vecs[:, dimension] >= avg_dim_val)] # 평균값 이상인 회전 벡터 목록 
        # Calculate the new centroids
        centroids.append(np.average(below_avg_rot_vecs, axis=0)) # 새로운 중심점 계산 
        centroids.append(np.average(above_avg_rot_vecs, axis=0)) # 새로운 중심점 계산 
        return centroids

    # K-means 실행 함수 
    def calc_k_means(self, centroids="k-means++"):
        """
        Performs KMeans on the rotation vectors.
        :return: KMeans results
        """
        # Scikit-learn의 KMeans 사용 
        k_means = KMeans(
            n_clusters=self.current_k, # 클러스터 개수 
            n_init=self.k_means_n_init, # 초기 중심점을 다르게 설정하여 몇 번 실행할지 
            max_iter=self.k_means_max_iter, # 한 번 실행할 때 최대 몇 번 반복할지 
            init=centroids # 클러스터 초기 중심점들 
        ).fit(self.rotation_vectors) # 클러스터링 실행 
        clusters = {}

        # K-means 결과 분류된 클러스터별 회전 벡터들을 저장 
        # Store the rotation vectors corresponding to the clusters
        for i in range(self.current_k):
            clusters[i] = self.rotation_vectors[(k_means.labels_ == i)]

        return k_means, clusters

    # 잔기 segment 추출 함수 
    # K-means가 클러스터링한 라벨을 잔기 순서와 연결해 연속된 구간을 찾음 (서열상 떨어진 잔기들이 같은 클러스터에 포함될 수 있기 때문)
    def determine_segments(self):
        """
        Gets segments from the array of K-Means labels where the segments contain the same cluster ID labels in a row.
        :return:    A dictionary where the keys are the KMean label cluster IDs and the values are a 2D array of [start, end]
                    where start and end are the indices in the KMeans labels where the segment starts and end.
        """
        # 변수 초기화 
        # Initialise the label checker with the first label
        current_label_to_check = self.k_means_results.labels_[0]
        # The starting index of the segment
        start_index = 0
        # The end index of the segment
        end_index = 0
        # Initialise the dictionary of arrays to store the segments' indices
        segment_indices = {key: np.array([[]], dtype=int) for key in range(self.current_k)} # [시작 index, 끝 index] 
                                                                                            # e.g., 0: [2,8], [11,15], 1: [9,10]

        # Iterate through each label
        for i in range(len(self.k_means_results.labels_)):
            # i번째 라벨 != 현재 라벨인 경우 => 배열에 저장하고, 다음 segment로 이동 
            # e.g., labels = [0, 0, 0, 1, 1] 일 때, segment 0~2를 저장하고, segment 시작 index 업데이트 
            # When the label is not equal to the checker, it means the segment ends there and a new segment is to be
            # created.
            if self.k_means_results.labels_[i] != current_label_to_check:
                # [시작 index, 끝 index]를 배열에 저장 
                # The segment's start and end indices are obtained and stored.
                temp = np.append(segment_indices[current_label_to_check], [[start_index, end_index]],
                                 axis=0 if segment_indices[current_label_to_check].shape[1] > 0 else 1)
                segment_indices[current_label_to_check] = temp

                # 변수 업데이트 
                # Set the label checker with the new label found
                current_label_to_check = self.k_means_results.labels_[i] # 현재 라벨 업데이트 
                # Reset the segment's start index
                start_index = i # segment 시작 index 업데이트 
            end_index = i

            # 마지막 라벨 처리 
            # This is used if the final label is reached
            if i == len(self.k_means_results.labels_) - 1:
                temp = np.append(segment_indices[current_label_to_check], [[start_index, end_index]],
                                 axis=0 if segment_indices[current_label_to_check].shape[1] > 0 else 1)
                segment_indices[current_label_to_check] = temp
                # segment_indices[current_element_to_check].append((start_index, i))

        # 클러스터가 잔기 개수의 최소 기준을 충족하는지 검사 
        cluster_residues_too_little = False
        # segment들을 순회 
        # Checks whether each cluster's total residues have minimum domain size. If a cluster is less than minimum
        # domain size, it means that the clustering will stop.
        for indices in segment_indices.values():
            num_residues = indices[:, 1] + 1 - indices[:, 0] # segment의 잔기 개수 
            # [A6 기존 코드] 최소 도메인 크기 20이 하드코딩되어 param.txt의 domain= 값이 반영되지 않음
            # if sum(num_residues) < 20:
            # [A6 수정] 하드코딩된 20 대신 파라미터로 받은 최소 도메인 크기(self.domain) 사용
            if sum(num_residues) < self.domain:
                cluster_residues_too_little = True # 클러스터의 잔기 개수가 최소 기준보다 작은지 여부
                break

        return segment_indices, cluster_residues_too_little

    # 고정 도메인 결정 함수 
    def find_fixed_domain(self, domains):
        """
        Takes the domains of one of the protein conformation and determines which domain has the most number of domains
        connected to it.
        :return chosen_domain:  The index/id of the domain with the most connected domains. Domain ID is the same as the
                                index of the domain
        """
        # 도메인 개수가 2개 이하인 경우 => 고정 도메인 = 잔기 수가 가장 많은 도메인 
        # If there are only 2 domains, the fixed domain is the domain with the largest number of residues
        if len(domains) <= 2:
            domain_sizes = [sum(d.segments[:, 1] + 1 - d.segments[:, 0]) for d in domains]
            chosen_domain = np.argmax(domain_sizes)
            return chosen_domain

        # 도메인 개수가 2개 초과인 경우 => 고정 도메인 = 연결된 다른 도메인 개수가 가장 많은 도메인 
        # Get the segments from each domain
        segments = [d.segments for d in domains] # 도메인이 포함하는 segment들
        # Prepare a dictionary that stores the domain ID as key and the value is an array that will hold other domain
        # IDs that the domain is connected to
        connectivity = {d: np.array([]) for d in range(len(domains))} # 도메인이 다른 도메인과 얼마나 연결되어있는지를 저장한 딕셔너리 
        # 도메인들을 순회  
        # For each domain
        for curr_d in domains:
            # Get the indices that are before and after the indices of the domain's segments
            prev_indices = segments[curr_d.domain_id][:, 0] - 1 # segment의 시작 바로 앞 잔기 index
            next_indices = segments[curr_d.domain_id][:, 1] + 1 # segment의 끝 바로 뒤 잔기 index
            ''' e.g., segments = [[10, 19], [40, 49]] 일 떄, 
                      prev_indices = [9, 39],
                      next_indices = [20, 50] '''
                                                                
            # 다른 도메인들을 순회 
            # For each of the other domains
            for d in domains:
                if curr_d.domain_id == d.domain_id:
                    continue
                # Check if any before and after indices are in the segment list of the domain
                prev_hits = np.in1d(prev_indices, segments[d.domain_id]) # 도메인의 segment의 시작 바로 앞 잔기가 다른 도메인의 segment에 포함되어 있는지 여부
                next_hits = np.in1d(next_indices, segments[d.domain_id]) # 도메인의 segment의 끝 바로 뒤 잔기가 다른 도메인의 segment에 포함되어 있는지 여부
                # 도메인의 segment의 시작 바로 앞 또는 끝 바로 뒤 잔기가 다른 도메인의 segment에 포함되어 있는 경우 => 도메인의 connectivity 딕셔너리에 다른 도메인을 추가 
                if np.any([prev_hits, next_hits]):
                    temp = np.append(connectivity[curr_d.domain_id], d.domain_id)
                    connectivity[curr_d.domain_id] = temp
                    temp = np.append(connectivity[d.domain_id], curr_d.domain_id) # 다른 도메인의 connectivity 딕셔너리에도 도메인을 추가 
                    connectivity[d.domain_id] = temp

        # 도메인의 connectivy 딕셔너리에 저장된 다른 도메인들 개수 
        # Can there be multiple max connectivities?
        # https://datagy.io/python-get-dictionary-key-with-max-value/
        connectivity = {key: np.unique(value).size for key, value in connectivity.items()}

        # 고정 도메인 = 연결된 다른 도메인 개수가 가장 많은 도메인 
        chosen_domain = max(connectivity, key=connectivity.get)
        return chosen_domain

    # 질량 가중 구조 정렬 함수 
    def mass_weighted_fit(self, dynamic_domain: Domain, fixed_domain: Domain):
        """
        Performs a mass-weighted protein best fit on a domain pair to get a new set of coordinates of a domain pair.
        :param dynamic_domain: The domain connected to the fixed domain
        :param fixed_domain: The fixed domain
        # :return r_1:    A SupResult object containing RMSD, Center 1, Center 2, Rotation Matrix, and Translation Vector
        #                 of Protein 1
        :return slide_window_1: The slide window residue chain of Protein 1 after fitting (transformation)
                                to Protein 2's position
        """
        # 변수 초기화
        slide_window_1 = self.protein_1.get_slide_window_residues() # 단백질 1의 sliding window 잔기 
        slide_window_2 = self.protein_2.get_slide_window_residues() # 단백질 2의 sliding window 잔기 
        # Lists to store the backbone atom coordinates of dynamic and fixed domain residues together in Protein 1 and 2.
        coords_1 = []
        coords_2 = []
        # The weights for each atom
        weights = []

        # 고정 도메인과 동적 도메인의 원자 개수 및 가중치 
        # Get number of residues in the dynamic and fixed domains and calculate the weights for the atoms.
        dynamic_domain_num_atoms = dynamic_domain.num_residues * len(self.atoms_to_use) # 동적 도메인의 원자 개수
        fixed_domain_num_atoms = fixed_domain.num_residues * len(self.atoms_to_use) # 고정 도메인의 원자 개수 
        dynamic_weight = 1 / dynamic_domain_num_atoms # 동적 도메인의 가중치 # e.g., 동적 도메인의 원자 개수 = 150일 때, 가중치 = 1/150 
        fixed_weight = 1 / fixed_domain_num_atoms # 고정 도메인의 가중치

        # 동적 도메인의 잔기들의 원자 좌표 
        # In the dynamic domain, get the coordinates of the atoms in the segments and their weights and store into the lists
        for s in dynamic_domain.segments: # segment 
            for i in range(s[0], s[1] + 1): # 잔기 
                for a in self.atoms_to_use: # 원자 
                    coords_1.append(slide_window_1[i][a][0].pos) # 단백질 1의 원자 좌표 
                    coords_2.append(slide_window_2[i][a][0].pos) # 단백질 2의 원자 좌표 
                    weights.append(dynamic_weight) # 동적 도메인의 가중치 

        # 고정 도메인의 잔기들의 원자 좌표 
        # Same with the fixed domain
        for s in fixed_domain.segments: # segment 
            for i in range(s[0], s[1] + 1): # 잔기 
                for a in self.atoms_to_use: # 원자 
                    coords_1.append(slide_window_1[i][a][0].pos) # 단백질 1의 원자 좌표 
                    coords_2.append(slide_window_2[i][a][0].pos) # 단백질 2의 원자 좌표 
                    weights.append(fixed_weight) # 고정 도메인의 가중치 

        # 단백질 1과 2의 잔기 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고)
        # The superposition result of Protein 2 fitting onto Protein 1
        r: gemmi.SupResult = gemmi.superpose_positions(coords_1, coords_2, weights)
        slide_window_2.transform_pos_and_adp(r.transform) # 계산된 변환 행렬을 단백질 2의 sliding window 좌표 전체에 적용 => 단백질 2가 단백질 1의 좌표계에 맞춰짐 
        
        # return r_1, r_2, slide_window_1, slide_window_2
        return r, slide_window_2

    # 고정 도메인만을 사용한 구조 정렬 함수 
    def fit_fixed_dom(self, dynamic_domain: Domain, fixed_domain: Domain):
        print(f"Fitting fixed domain {fixed_domain.domain_id} onto dynamic domain {dynamic_domain.domain_id}...")
        """
        Performs a fixed-domain-only protein best fit following Fortran DynDom approach.
        Fits conformation 2's fixed domain onto conformation 1's fixed domain, moving entire conformation 2.
        :param dynamic_domain: The domain connected to the fixed domain (not used in fitting)
        :param fixed_domain: The fixed domain (used as sole basis for fitting)
        :return r: A SupResult object containing RMSD, Center 1, Center 2, Rotation Matrix, and Translation Vector
        :return slide_window_2: The slide window residue chain of Protein 2 after fitting (transformation)
                                to Protein 1's fixed domain position
        """
        # 변수 초기화 
        slide_window_1 = self.protein_1.get_slide_window_residues() # 단백질 1의 sliding window 잔기 
        slide_window_2 = self.protein_2.get_slide_window_residues() # 단백질 2의 sliding window 잔기 
        # Lists to store the backbone atom coordinates of ONLY the fixed domain residues in Protein 1 and 2.
        coords_1 = [] 
        coords_2 = []

        # 고정 도메인의 잔기들의 원자 좌표 
        # Extract coordinates from ONLY the fixed domain segments (dynamic domain is ignored for fitting)
        for s in fixed_domain.segments: # segment 
            for i in range(s[0], s[1] + 1): # 잔기 
                for a in self.atoms_to_use: # 원자 
                    coords_1.append(slide_window_1[i][a][0].pos) # 단백질 1의 원자 좌표 
                    coords_2.append(slide_window_2[i][a][0].pos) # 단백질 2의 원자 좌표 

        # 단백질 1과 2의 잔기 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고) 
        # The superposition result of Protein 2's fixed domain fitting onto Protein 1's fixed domain
        # This transformation will be applied to the ENTIRE Protein 2 slide window
        r: gemmi.SupResult = gemmi.superpose_positions(coords_1, coords_2) # 이 함수에서는 weights 전달 안 함 
        slide_window_2.transform_pos_and_adp(r.transform) # 계산된 변환 행렬을 단백질 2의 sliding window 좌표 전체에 적용 => 단백질 2가 단백질 1의 좌표계에 맞춰짐 
        
        return r, slide_window_2

    ''' mass_weighted_fit() vs. fit_fixed_dom() 비교 
        정렬에 사용하는 영역: mass_weighted_fit() - Fixed + Dynamic,       fit_fixed_dom() - Fixed만                
        가중치             : mass_weighted_fit() - 도메인별 균등 총 가중치, fit_fixed_dom() - 별도 가중치 없음 '''

    # 도메인 분할 타당성 검증 함수 
    ''' External motion과 Internal motion의 비율을 계산 
        도메인 내부 변형보다 외부적인 움직임이 더 커야 한다는 논리
        Internal motion: 도메인 내부에서 발생하는 구조적 변형 e.g., 도메인이 변형되거나, 잔기 사이의 상대적인 위치가 변형 
        External motion: 도메인이 다른 도메인에 대해 이동하거나 회전하는 운동 '''
    def check_ratios(self, transformed_protein, dynamic_domain: Domain, fixed_domain: Domain):
        """
        Checks the ratio of external to internal domain movements of each fixed-connected domain pairs.
        :param transformed_protein: The mass-weight-fitted Protein slide window chain .
        :param dynamic_domain: The domain connected to the fixed domain
        :param fixed_domain: The fixed domain
        :return:
        """
        # '단백질 1에 맞춰 정렬된 단백질 2'에 맞춰 단백질 1의 고정 도메인(reference 도메인)을 중첩 
        # Superimpose the fixed domain of the original protein onto the mass-weighted fitted protein
        fixed_domain_r: gemmi.SupResult = self.superimpose_domain(transformed_protein, fixed_domain)
        fixed_domain_num_atoms = fixed_domain.num_residues * len(self.atoms_to_use) # 고정 도메인의 원자 개수 

        # 고정 도메인의 internal motion, external motion 
        # Calculate the internal and external motions
        fixed_domain_int_msf = self.calc_domain_int_msf(fixed_domain_num_atoms, fixed_domain_r) # internal motion 
        fixed_domain_ext_msf = self.calc_domain_ext_msf(fixed_domain, fixed_domain_r) # external motion 

        # '단백질 1에 맞춰 정렬된 단백질 2'에 맞춰 단백질 1의 동적 도메인을 중첩 
        # Same for the dynamic domain
        dynamic_domain_r: gemmi.SupResult = self.superimpose_domain(transformed_protein, dynamic_domain)
        domain_num_atoms = dynamic_domain.num_residues * len(self.atoms_to_use) # 동적 도메인의 원자 개수 

        # 동적 도메인의 internal motion, external motion 
        connected_domain_int_msf = self.calc_domain_int_msf(domain_num_atoms, dynamic_domain_r) # internal motion 
        connected_domain_ext_msf = self.calc_domain_ext_msf(dynamic_domain, dynamic_domain_r) # external motion 

        # external motion / internal motion ratio 계산 
        ratio = self.calc_ext_int_ratio(fixed_domain_ext_msf, fixed_domain_int_msf, fixed_domain_num_atoms,
                                        connected_domain_ext_msf, connected_domain_int_msf, domain_num_atoms)
        # 계산된 ratio가 최소 기준을 충족하지 않은 경우 => 거부 
        if ratio < self.ratio:
            print("Ratio below minimum criteria. Break.")
            return False
        # 계산된 ratio가 최소 기준을 충족한 경우 => 동적 도메인 객체에 ratio를 저장
        else:
            # [A5 참고] 한 동적 도메인에 reference가 여러 개면 이 값은 마지막 쌍의 ratio로 덮어써짐
            #          → 쌍별 값은 check_ratios_hierarchical()에서 self.pair_ratios에 따로 저장하기 때문에 잃는 값이 없음
            dynamic_domain.ratio = ratio
            return True

    # '단백질 1에 맞춰 정렬된 단백질 2'에 맞춰 단백질 1의 도메인을 중첩하는 함수
    def superimpose_domain(self, residue_span, domain: Domain, protein=1):
        """
        Superimposes each Protein domain's original residue atoms onto the transformed residue atoms
        :param residue_span: A ResidueSpan object
        :param domain: Domain object
        :param protein: The ID of the Protein to be used to superimpose onto residue_span
        :return results: A list of gemmi.SupResult objects
        """
        # 변수 초기화 
        # Get the original chain from the Protein that will be used to superimpose onto the target
        protein: Protein = self.protein_1 if protein == 1 else self.protein_2 # 단백질 1 또는 2 (여기서는 1로 지정됨)
        fitting_chain: gemmi.ResidueSpan = protein.get_slide_window_residues() # 단백질의 sliding window 잔기 
        # Original residue atoms as the fitting
        fitting_coords = [] # 단백질 1의 도메인의 원자 좌표들 목록 
        # The transformed residue atoms as the target
        target_coords = [] # '단백질 1에 맞춰 정렬된 단백질 2'의 원자 좌표들 목록 
        # 원자 좌표 
        for s in domain.segments: # segment 
            for si in range(s[0], s[1] + 1): # 잔기 
                for a in self.atoms_to_use: # 원자 
                    fitting_coords.append(fitting_chain[si][a][0].pos) # 단백질 1의 도메인의 원자 좌표들 목록에 추가 
                    target_coords.append(residue_span[si][a][0].pos) # '단백질 1에 맞춰 정렬된 단백질 2'의 원자 좌표들 목록에 추가

        # '단백질 1에 맞춰 정렬된 단백질 2'와 단백질 1의 잔기 좌표를 중첩하기 위한 최적의 회전 및 이동 변환을 계산 - QCP 알고리즘 사용 (README 부연 설명 참고) 
        # Superpose the domain residue atoms onto the target residue atoms
        r = gemmi.superpose_positions(target_coords, fitting_coords)
        return r

    # 도메인의 internal motion 계산 함수 
    def calc_domain_int_msf(self, domain_atoms: int, r: gemmi.SupResult):
        """
        Calculates the domain's internal Mean Square Fluctuation
        :param domain_atoms: The specified domain's number of atoms
        :param r: The gemmi.SupResult associated with the domain
        :return:
        """
        return (r.rmsd ** 2) * domain_atoms

    # 도메인의 external motion 계산 함수 
    def calc_domain_ext_msf(self, domain, r, protein_id=1):
        """
        Calculates the domain's external Mean Square Fluctuation. The function first transforms the domain chain using
        the given r, then calculates the displacement vectors between atoms of the original domain chain and the
        transformed domain chain.
        :param domain: A Domain object
        :param r: The gemmi.SupResult associated with the domain
        :param protein_id: The ID of the Protein used
        :return:
        """
        # 변수 초기화 
        protein: Protein = self.protein_1 if protein_id == 1 else self.protein_2 # 단백질 1 또는 2 (여기서는 1로 지정됨)
        slide_residues = protein.get_slide_window_residues() # 단백질의 sliding window 잔기 
        original_chain: gemmi.Chain = gemmi.Chain(protein.chain_param) # 원래 구조의 좌표 
        transformed_chain: gemmi.Chain = gemmi.Chain(protein.chain_param) # 변환된 구조의 좌표 

        # 도메인의 잔기들의 원자 좌표 
        for s in domain.segments: # segment 
            for i in range(s[0], s[1]+1): # 잔기 
                original_chain.add_residue(slide_residues[i]) # 원래 구조의 잔기 
                transformed_chain.add_residue(slide_residues[i]) # 변환된 구조의 잔기 
        transformed_polymer: gemmi.ResidueSpan = transformed_chain.get_polymer() # 변환 행렬을 적용할 잔기들 
        transformed_polymer.transform_pos_and_adp(r.transform) # 변환 행렬을 적용 
        
        # 원자별 변위 계산 
        ext_msf = 0 # external motion 
        # 원래 구조의 잔기를 순회 
        for r in range(len(original_chain)): # 잔기 
            for a in self.atoms_to_use: # 원자 
                atom_coords = np.asarray(original_chain[r][a][0].pos.tolist()) # 원래 구조의 원자 좌표를 numpy 배열로 변환
                transformed_atom_coords = np.asarray(transformed_chain[r][a][0].pos.tolist()) # 변환된 구조의 원자 좌표를 numpy 배열로 변환 
                disp_vec = atom_coords - transformed_atom_coords # 원래 구조의 좌표 - 변환된 구조의 좌표 
                sum_disp = np.sum(disp_vec ** 2) # 각 차이를 제곱하여 합산 
                ext_msf += sum_disp # 누적 

        return ext_msf

    # external motion / internal motion ratio 계산
    def calc_ext_int_ratio(self, fixed_ext, fixed_int, fixed_num_residues,
                           dynamic_ext, dynamic_int, dynamic_num_residues):
        """
        Calculate the ratio of external to internal domain motions
        :param fixed_ext: External motion of the fixed domain
        :param fixed_int: Internal motion of the fixed domain
        :param fixed_num_residues: Number of residues in the fixed domain
        :param dynamic_ext: External motion of the dynamic domain
        :param dynamic_int: Internal motion of the dynamic domain
        :param dynamic_num_residues: Number of residues in the dynamic domain
        :return:
        """
        sum_exts = (fixed_ext/fixed_num_residues) + (dynamic_ext / dynamic_num_residues) # external motion / 원자 개수 를 합산 (num_residues라고 되어있지만 실제 호출에서는 num_atoms를 전달하고 있음)
        sum_ints = (fixed_int/fixed_num_residues) + (dynamic_int / dynamic_num_residues) # internal motion / 원자 개수 를 합산 
        # [B5 기존 코드] ratio = math.sqrt(sum_exts/sum_ints)
        # [B5 수정] internal motion이 0이면(두 도메인이 각각 완벽히 중첩되면) 0으로 나누어 ZeroDivisionError가 발생하므로 방어
        #          - sum_ints = 0, sum_exts > 0: 도메인 내부 변형 없이 도메인끼리만 움직임 => ratio = inf (ratio 최소 기준 통과)
        #          - sum_ints = 0, sum_exts = 0: 운동 자체가 없음 => ratio = 0 (ratio 최소 기준 미달로 거부)
        if sum_ints <= 0:
            ratio = float('inf') if sum_exts > 0 else 0.0
        else:
            ratio = math.sqrt(sum_exts/sum_ints)
        return ratio

    # 계층적 도메인 운동 검증 함수 
    ''' 모든 도메인이 하나의 기준 도메인에 직접 연결되는 것은 아닐 수 있으므로 계층적 방식을 도입 
        e.g., - Domain 0은 기준 도메인
              - Domain 1은 Domain 0을 기준으로 움직임
              - Domain 2는 Domain 1을 기준으로 움직임
              이런 구조라면 Domain 2를 Domain 0과 직접 비교하는 것보다 Domain 1과 비교하는 것이 더 적절할 수 있음 '''
    def check_ratios_hierarchical(self, temp_domains):
        """
        Check ratios using hierarchical domain reference system
        Replace the existing single-fixed-domain ratio checking
        """
        # 변수 초기화 
        # Create hierarchical system for this set of domains
        hierarchy_system = HierarchicalDomainSystem(temp_domains) # 계층 객체 생성 
        analysis_pairs = hierarchy_system.get_analysis_pairs() # 분석할 도메인 쌍 
        all_ratios_met = True # 모든 도메인 쌍이 기준을 충족했는지 여부 
        ratios = []
        pair_ratios = {} # [A5 추가] 도메인 쌍별 ratio 목록 ((동적, reference) → ratio)

        # 분석할 도메인 쌍이 없는 경우 => 계층 객체 저장, 분석 쌍은 빈 리스트로 초기화
        if not analysis_pairs:
            print("No analysis pairs found - single domain or no connections")
            # [A4 기존 코드] self.hierarchy_system / self.analysis_pairs를 업데이트하지 않고 바로 성공(True) 반환
            #               → 이전 k에서 저장된 계층 정보와 분석 쌍이 그대로 남음 
            '''              e.g., [이전 k]
                                   temp_domains   = [D0, D1, D2]           # 도메인 3개
                                   analysis_pairs = [(1, 0), (2, 1)]       # D1→D0, D2→D1 
                                    → self.analysis_pairs = [(1, 0), (2, 1)] 저장 
                                   [현재 k]
                                   temp_domains   = [D0]                   # 도메인 1개
                                   analysis_pairs = []                     # 분석할 도메인 쌍 없음
                                   → return True (성공 처리)
                                   → self.domains = [D0]                   # 새 값으로 바뀜
                                   → self.analysis_pairs = [(1, 0), (2, 1)] # ❌ k=3의 값이 그대로 남음
                                   → self.hierarchy_system = k=3의 계층     # ❌ k=3의 계층이 그대로 남음 '''
            # return True  # Single domain case
            # [A4 수정] 현재 domains 기준의 계층 객체를 저장하고, 분석 쌍은 빈 리스트로 초기화
            self.hierarchy_system = hierarchy_system
            self.analysis_pairs = []
            self.pair_ratios = {} # [A5 추가] 분석 쌍이 없으므로 쌍별 ratio도 초기화
            return True  # Single domain case

        # 분석할 도메인 쌍들을 순회 
        for moving_domain_id, reference_domain_id in analysis_pairs: # 도메인 쌍: (동적 도메인, reference 도메인)
            # 변수 초기화 
            moving_domain = temp_domains[moving_domain_id] # 동적 도메인 
            reference_domain = temp_domains[reference_domain_id] # reference 도메인 
            
            print(f"Analyzing Domain {moving_domain_id} relative to Domain {reference_domain_id}")

            # 질량 가중 구조 정렬  
            # Perform mass-weighted fit between specific domain pair
            r, transformed_slide_window = self.mass_weighted_fit(moving_domain, reference_domain)

            # 도메인 분할 타당성 검증 
            # Check ratios for this specific pair
            ratio_met = self.check_ratios(transformed_slide_window, moving_domain, reference_domain) # External motion과 Internal motion의 비율을 계산 

            # 도메인 분할 타당성을 충족하지 않는 경우 => 실패 
            if not ratio_met:
                print(f"Ratio not met for Domain {moving_domain_id} relative to Domain {reference_domain_id}")
                all_ratios_met = False
                break
            # 도메인 분할 타당성을 충족한 경우 => 성공, ratio 저장 
            else:
                print(f"Ratio satisfied: {moving_domain.ratio:.3f}")
                ratios.append(moving_domain.ratio)
                # [A5 추가] check_ratios()가 moving_domain.ratio를 덮어쓰므로, 덮어써지기 전에 쌍별로 저장
                pair_ratios[(moving_domain_id, reference_domain_id)] = moving_domain.ratio

        # 분석 도메인 쌍들 모두 충족한 경우 => 객체에 계층 구조와 분석 도메인 쌍들 저장 
        # Store the hierarchy system for later use
        if all_ratios_met:
            self.hierarchy_system = hierarchy_system
            self.analysis_pairs = analysis_pairs
            self.pair_ratios = pair_ratios # [A5 추가] 도메인 쌍별 ratio 저장
        
        return all_ratios_met

    # 최상위 계층 도메인 반환 함수 
    def get_hierarchical_fixed_domain(self):
        """
        Get the global reference domain from hierarchy (first in hierarchy)
        This replaces the single fixed domain for global operations
        """
        # 계층 객체가 있고, 계층이 있는 경우 => 첫 번째 도메인을 반환 
        if hasattr(self, 'hierarchy_system') and self.hierarchy_system:
            return self.hierarchy_system.domain_hierarchy[0]
        # 계층 객체가 없거나, 계층이 없는 경우 => find_fixed_domain() 방식을 사용 
        else:
            # Fallback to original method
            return self.find_fixed_domain(self.domains)

