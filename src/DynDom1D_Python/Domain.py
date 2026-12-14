''' 도메인 객체 정의 - 초기화, 도메인에 잔기 segment 추가, 도메인의 잔기 계수 계산 함수 '''

import numpy as np


class Domain:
    # 도메인 객체 초기화 함수 
    def __init__(self, cluster_id: int, dom_id: int, segments):
        self.cluster_id = cluster_id
        self.domain_id = dom_id
        # Array of segments of the Protein 1 chain in the format [start, end] where start is the starting index of the
        # segment in the chain (Not the residue number) and end is the end index of the segment in the chain (Also not
        # the residue number).
        self.segments: np.array = np.sort(segments, axis=0)
        self.arrow_coords = None # 도메인의 움직임을 표현하는 화살표 좌표 
        self.num_residues = 0
        self.count_residues()
        self.fit_result = None # 도메인에 대한 구조 정합 결과 
        self.ratio = 0
        self.rot_angle = None # 도메인의 회전 각도 
        self.screw_axis = None # 도메인의 회전축의 단위 벡터 
        self.translation = 0 # 도메인의 축 방향 이동량 
        self.disp_vec = None # 도메인의 변위 벡터 
        self.point_on_axis = None # 나사축 위의 한 점 
        self.rmsd = 0 # 구조 정합 후의 rmsd(평균 제곱근 편차) 
        self.bend_res = {}

    def __str__(self):
        return f"\nDomain ID : {self.domain_id} \n" \
               f"Cluster ID : {self.cluster_id} \n" \
               f"Number of Segments : {self.segments.shape[0]} \n" \
               f"Segments List : {self.segments} \n" \
               f"Number of Residues : {self.num_residues}\n"

    def __repr__(self):
        return f"\nDomain ID : {self.domain_id} \n" \
               f"Cluster ID : {self.cluster_id} \n" \
               f"Number of Segments : {self.segments.shape[0]} \n" \
               f"Segments List : {self.segments} \n" \
               f"Number of Residues : {self.num_residues}\n"

    # 도메인에 잔기 segment 추가 함수 
    def add_segment(self, segment, add_at_left_side=False):
        """
        Adds segment into the list of segments. Rather than simply adding an array, finds the index where the
        given segment connects with the existing segments of the domain. The given segment will be added on the right
        side of the segment unless use_end_index is True
        Example:
        Domain segments = [[6, 53] [97, 142]]
        Given segment = [54, 62]
        --------------------After adding---------------------
        Domain segments = [[6, 62] [97, 142]]
        ============================================================================================================
        :param segment: The segment to be added
        :param add_at_left_side:   Determines if end index of the given segment is used to connect to the segment. This is
                                for when the given segment is at the start of the chain
        Example:
        Domain segments = [[7, 34] [54, 67]]
        Given segment = [0, 6]
        --------------------After adding---------------------
        Domain segments = [[0, 34] [54, 67]]
        :return:
        """
        # segment의 왼쪽에 추가하는 경우 
        if add_at_left_side:
            # Get the index where the segment joins. There should only be one index found.
            index = np.where(self.segments[:, 0] == (segment[1] + 1)) # segment들 중 시작 index = 추가할 segment의 끝 바로 뒤 index 인 segment
            self.segments[index[0][0]][0] = segment[0] # segment의 시작 index를 추가할 segment의 시작 index로 변경 
            ''' e.g., Domain segments = [[7, 34] [54, 67]]
                      Given segment = [0, 6]
                      --------------------After adding---------------------
                      Domain segments = [[0, 34] [54, 67]] '''
        # segment의 오른쪽에 추가하는 경우 
        else:
            # Get the index where the segment joins. There should only be one index found.
            index = np.where(self.segments[:, 1] == (segment[0] - 1)) # segment들 중 끝 index = 추가할 segment의 시작 바로 앞 index 인 segment
            # If the index to find is: 78
            # If the segments are:
            # [ [34 45]
            #   [78 95] ]
            # Then the index will be returned as
            # ( array([0, 0], dtype=int64),
            #   array([1, 0], dtype=int64) )
            self.segments[index[0][0]][1] = segment[1] # segment의 끝 index를 추가할 segment의 끝 index로 변경 
            ''' e.g., Domain segments = [[6, 53] [97, 142]]
                      Given segment = [54, 62]
                      --------------------After adding---------------------
                      Domain segments = [[6, 62] [97, 142]] '''
            
        self.segments = np.sort(self.segments, axis=0) # segment 정렬 
        self.num_residues += segment[1] + 1 - segment[0] # 잔기 개수 업데이트 

        # 연속된 segment들 병합 
        while True: # 연속된 segment가 없을 때까지 반복 
            no_continuous_segments = True
            # 도메인의 segment들을 순회 
            for i in range(self.segments.shape[0]-1): # segment 
                if self.segments[i][1] + 1 == self.segments[i+1][0]: # 현재 segment의 끝 index 바로 뒤 = 다음 segment의 시작 index 인 경우
                    no_continuous_segments = False
                    self.segments[i][1] = self.segments[i+1][1] # 현재 segment의 끝 index를 다음 segment의 끝 index로 변경 
                    self.segments = np.delete(self.segments, i+1, axis=0) # 다음 segment 삭제 
                    break
                ''' e.g., segments = [[6, 62],
                                      [63, 80],
                                      [97, 142]] 
                          변경 후 => [[6, 80],
                                      [97, 142]] '''
            if no_continuous_segments: # 더 이상 연속된 segment가 없는 경우 => 종료 
                break

    # 도메인의 잔기 개수 계산 함수 
    def count_residues(self):
        self.num_residues = sum(self.segments[:, 1] + 1 - self.segments[:, 0])

