from __future__ import annotations
from typing import TYPE_CHECKING
import json
from pathlib import Path
from typing import Any, Dict, List, Union, Optional
from pydantic import BaseModel, Field, root_validator
from block_finder import BlockFinder

if TYPE_CHECKING:
    from block_finder import BlockResult  # 타입체크 전용, 런타임 import 안 됨


class DataSource(BaseModel):
    type: str
    sql: Optional[str] = None

class Variable(BaseModel):
    name: str
    description: str
    type: str
    dataSource: Optional[DataSource] = None

class ProcessData(BaseModel):
    name: str
    type: str
    table: Optional[str] = None
    description: Optional[str] = None
    dataSource: Optional[DataSource] = None

class ProcessRole(BaseModel):
    name: str
    endpoint: Optional[Any] = None
    resolutionRule: Optional[str] = None
    
class ProcessActivity(BaseModel):
    name: str
    id: str
    type: str
    description: str
    instruction: Optional[str] = None
    attachedEvents: Optional[List[str]] = Field(default_factory=list)
    role: str
    inputData: Optional[List[str]] = Field(default_factory=list)
    outputData: Optional[List[str]] = Field(default_factory=list)
    checkpoints: Optional[List[str]] = Field(default_factory=list)
    pythonCode: Optional[str] = None
    tool: Optional[str] = None
    properties: Optional[str] = None
    duration: Optional[int] = None
    srcTrg: Optional[str] = None
    agent: Optional[str] = None
    agentMode: Optional[str] = None
    orchestration: Optional[str] = None
    isDeploy: Optional[bool] = False
    
    def __hash__(self):
        return hash(self.id)  # 또는 다른 고유한 속성을 사용

    def __eq__(self, other):
        if isinstance(other, ProcessActivity):
            return self.id == other.id  # 또는 다른 비교 로직을 사용
        return False

class SubProcess(BaseModel):
    name: str
    id: str
    type: str
    role: str
    attachedEvents: Optional[List[str]] = Field(default_factory=list)
    properties: Optional[str] = None
    duration: Optional[int] = None
    srcTrg: Optional[str] = None
    children: Optional["ProcessDefinition"] = None
    description: Optional[str] = None
    instruction: Optional[str] = None

class ProcessSequence(BaseModel):
    id: str
    name: Optional[str] = None
    source: str
    target: str
    condition: Optional[str] = None
    properties: Optional[str] = None

class ProcessGateway(BaseModel):
    id: Optional[str] = None
    name: Optional[str] = None
    role: Optional[str] = None
    type: Optional[str] = None
    process: Optional[str] = None
    condition: Optional[Dict[str, Any]] = Field(default_factory=dict)
    conditionData: Optional[List[str]] = None
    properties: Optional[str] = None
    description: Optional[str] = None
    srcTrg: Optional[str] = None
    duration: Optional[int] = None
    agentMode: Optional[str] = None
    orchestration: Optional[str] = None
    @root_validator(pre=True)
    def check_condition(cls, values):
        if values.get('condition') == "":
            values['condition'] = {}
        return values

class ProcessDefinition(BaseModel):
    processDefinitionName: str
    processDefinitionId: str
    description: Optional[str] = None
    data: Optional[List[ProcessData]] = []
    roles: Optional[List[ProcessRole]] = []
    activities: Optional[List[ProcessActivity]] = []
    subProcesses: Optional[List[SubProcess]] = []
    sequences: Optional[List[ProcessSequence]] = []
    gateways: Optional[List[ProcessGateway]] = []
    version_tag: Optional[str] = None
    version: Optional[str] = None
    # 건 이름 형식(<%=instance.instanceId%> 같은 자리) — 이름 짓기 단계(semantic_naming)가 따르고, 그 형식으로 지은 이름은 기계적인 값으로 보지 않는다
    instanceNamePattern: Optional[str] = None

    def is_starting_activity(self, activity_id: str) -> bool:
        """
        Check if the given activity is the starting activity by verifying there's no previous activity.

        Args:
            activity_id (str): The ID of the activity to check.

        Returns:
            bool: True if it's the starting activity, False otherwise.
        """
        start_event_id = self.find_start_event_id()
        if not start_event_id:
            return False

        for sequence in self.sequences:
            if sequence.source == start_event_id and sequence.target == activity_id:
                return True
        return False

    def _is_start_typed_node(self, node_id: str) -> bool:
        """노드 타입이 startEvent 계열인지. (load_process_definition 이 events 를 gateways 로 합쳐둔다)"""
        node = self.find_gateway_by_id(node_id)
        return bool(node and "start" in str(getattr(node, "type", "") or "").lower())

    def find_start_event_id(self) -> Optional[str]:
        """프로세스의 시작 지점 노드 id 를 찾는다.

        id 문자열('start_event' 등)에 의존하지 않고 그래프 구조로 판별한다.
            시작 지점 = 나가는 연결(outgoing)은 있고 들어오는 연결(incoming)은 없는 노드
        보정 규칙:
            1) 후보가 여럿이면 type 이 startEvent 인 것을 우선한다.
            2) 서브프로세스 내부의 시작 이벤트는 제외한다.
               (노드의 process 필드가 subProcesses 의 id 를 가리키면 그 서브프로세스 소속이다)

        기존 구현은 type == "startEvent" 인 노드를 찾은 뒤 `start_event.id in seq.source` 로
        '부분 문자열' 비교를 해서, 시작 이벤트가 없으면 AttributeError 로 죽고
        id 가 'start_event' / 'start_event1' 처럼 겹치면 엉뚱한 시퀀스를 골랐다.
        """
        targets = {seq.target for seq in self.sequences}
        candidates: List[str] = []
        for seq in self.sequences:
            if seq.source and seq.source not in targets and seq.source not in candidates:
                candidates.append(seq.source)

        if not candidates:
            # 구조로 못 찾으면(모든 노드에 들어오는 연결이 있는 순환 구조 등) 타입으로 폴백
            node = next((g for g in self.gateways if str(getattr(g, "type", "")) == "startEvent"), None)
            return node.id if node else None

        # 서브프로세스 소속 시작 이벤트 제외
        sub_process_ids = {sp.id for sp in (self.subProcesses or [])} if hasattr(self, "subProcesses") else set()
        if sub_process_ids:
            top_level = []
            for cid in candidates:
                node = self.find_gateway_by_id(cid)
                owner = getattr(node, "process", None) if node else None
                if not (owner and owner in sub_process_ids):
                    top_level.append(cid)
            if top_level:
                candidates = top_level

        typed = next((cid for cid in candidates if self._is_start_typed_node(cid)), None)
        return typed or candidates[0]

    def find_initial_activity(self) -> Optional[ProcessActivity]:
        """
        프로세스에서 가장 먼저 실행해야 할 액티비티를 반환한다.

        시작 지점에서 연결을 따라가며 처음 만나는 액티비티를 찾으므로,
        시작 직후에 게이트웨이가 오는 정의도 올바르게 처리된다.
        """
        start_event_id = self.find_start_event_id()

        visited: set = set()
        queue: List[str] = [start_event_id] if start_event_id else []
        while queue:
            node_id = queue.pop(0)
            if not node_id or node_id in visited:
                continue
            visited.add(node_id)
            for seq in self.sequences:
                if seq.source != node_id:
                    continue
                activity = self.find_activity_by_id(seq.target)
                if activity:
                    return activity
                queue.append(seq.target)

        # 폴백: 들어오는 연결이 없는 액티비티
        targets = {seq.target for seq in self.sequences}
        return next((a for a in self.activities if a.id not in targets), None)

    def find_prev_activity(self, current_activity_id: str) -> Optional[ProcessActivity]:
        for sequence in self.sequences:
            if sequence.target == current_activity_id:
                activity = self.find_activity_by_id(sequence.source)
                if activity:
                    return activity
                else:
                    gateway = self.find_gateway_by_id(sequence.source)
                    if gateway:
                        for sequence in self.sequences:
                            if sequence.target == gateway.id:
                                return self.find_prev_activity(sequence.source)
        return None
    
    def find_prev_activities(self, activity_id, prev_activities=None, visited=None):
        if prev_activities is None:
            prev_activities = []
        if visited is None:
            visited = set()

        if activity_id in visited:
            return prev_activities

        visited.add(activity_id)

        # 현재 액티비티 또는 게이트웨이 찾기
        current = self.find_activity_by_id(activity_id)
        if current is None:
            current = self.find_gateway_by_id(activity_id)
            if current is None:
                return prev_activities

        # 현재 노드로 들어오는 모든 시퀀스 찾기
        incoming_sequences = [seq for seq in self.sequences if seq.target == activity_id]
        
        for sequence in incoming_sequences:
            source_id = sequence.source
            
            # 소스가 액티비티인 경우
            source_activity = self.find_activity_by_id(source_id)
            if source_activity and source_id not in visited:
                if source_activity not in prev_activities:
                    prev_activities.append(source_activity)
                self.find_prev_activities(source_id, prev_activities, visited)
                continue
            
            # 소스가 게이트웨이인 경우
            source_gateway = self.find_gateway_by_id(source_id)
            if source_gateway and source_id not in visited:
                self.find_prev_activities(source_id, prev_activities, visited)

        return prev_activities
    
    def find_block(self, activity_id: str) -> 'BlockResult':
        block_finder = BlockFinder(self)
        return block_finder.find_block(activity_id)
    
    
    def is_subprocess(self, node) -> bool:
        return getattr(node, "type", None) in ("subProcess", "subprocess", "SubProcess", "adHocSubProcess")

    def find_sub_process_by_id(self, node_id: str):
        for a in self.activities:
            if getattr(a, "id", None) == node_id and self.is_subprocess(a):
                return a
        return None

    def get_container_id(self, node_id: str):
        node = (
            self.find_activity_by_id(node_id)
            or self.find_sub_process_by_id(node_id)
            or self.find_gateway_by_id(node_id)
            or self.find_event_by_id(node_id)
        )
        if not node:
            return None
        return getattr(node, "srcTrg", None)

    def find_attached_activity(self, event_id: str) -> Optional[ProcessActivity]:
        for activity in self.activities:
            if getattr(activity, "attachedEvents", None):
                for attached_event in activity.attachedEvents:
                    if attached_event == event_id:
                        return activity
        return None

    def process_attached_events(self, activity, next_items, include_events=False, visited=None):
        if not hasattr(activity, "attachedEvents") or not activity.attachedEvents:
            return
        for attach_id in activity.attachedEvents:
            if visited is not None and attach_id in visited:
                continue
            attach_sub = self.find_sub_process_by_id(attach_id)
            if attach_sub:
                if attach_sub not in next_items:
                    next_items.append(attach_sub)
                continue
            attach_act = self.find_activity_by_id(attach_id)
            if attach_act:
                if attach_act not in next_items:
                    next_items.append(attach_act)
                if hasattr(attach_act, "attachedEvents") and attach_act.attachedEvents:
                    self.process_attached_events(attach_act, next_items, include_events, visited)
                continue

    def find_next_through_gateway(self, node_id: str, next_items: List, include_events: bool, visited: set):
        if node_id in visited:
            return
        visited.add(node_id)
        outgoing_sequences = [seq for seq in self.sequences if seq.source == node_id]
        for sequence in outgoing_sequences:
            target_id = sequence.target
            target_sub = self.find_sub_process_by_id(target_id)
            if target_sub:
                if target_sub not in next_items:
                    next_items.append(target_sub)
                self.process_attached_events(target_sub, next_items, include_events, visited)
                self.find_next_through_gateway(target_sub.id, next_items, include_events, visited)
                continue
            target_activity = self.find_activity_by_id(target_id)
            if target_activity:
                if target_activity not in next_items:
                    next_items.append(target_activity)
                self.process_attached_events(target_activity, next_items, include_events, visited)
                self.find_next_through_gateway(target_activity.id, next_items, include_events, visited)
                continue
            target_gateway = self.find_gateway_by_id(target_id)
            if target_gateway:
                has_event = False
                for seq2 in self.sequences:
                    if seq2.source == target_gateway.id:
                        ev = self.find_event_by_id(seq2.target)
                        if ev and include_events:
                            if ev not in next_items:
                                next_items.append(ev)
                            has_event = True
                if not has_event:
                    for seq2 in self.sequences:
                        if seq2.source == target_gateway.id:
                            self.find_next_through_gateway(target_gateway.id, next_items, include_events, visited)
                continue
            
    def find_next_item(self, current_item_id: str) -> Union[ProcessActivity, ProcessGateway]:
        for sequence in self.sequences:
            if sequence.source == current_item_id:
                source_id = sequence.target
                source_sub = self.find_sub_process_by_id(source_id)
                if source_sub:
                    return source_sub
                source_activity = self.find_activity_by_id(source_id)
                if source_activity:
                    return source_activity
                source_gateway = self.find_gateway_by_id(source_id)
                if source_gateway:
                    return source_gateway
        return None

    def find_next_activities(self, current_activity_id: str, include_events: bool = True):
        results: List = []
        visited: set = set()
        stack: List[str] = []
        for seq in self.sequences:
            if seq.source == current_activity_id:
                stack.append(seq.target)
        while stack:
            node_id = stack.pop()
            sub = self.find_sub_process_by_id(node_id)
            if sub:
                if sub not in results:
                    results.append(sub)
                self.process_attached_events(sub, results, include_events, visited)
                self.find_next_through_gateway(sub.id, results, include_events, visited)
                continue
            act = self.find_activity_by_id(node_id)
            if act:
                if act not in results:
                    results.append(act)
                self.process_attached_events(act, results, include_events, visited)
                self.find_next_through_gateway(act.id, results, include_events, visited)
                continue
            gw = self.find_gateway_by_id(node_id)
            if gw:
                has_event = False
                for seq2 in self.sequences:
                    if seq2.source == gw.id:
                        ev = self.find_event_by_id(seq2.target)
                        if ev and include_events:
                            if ev not in results:
                                results.append(ev)
                            has_event = True
                if not has_event:
                    for seq2 in self.sequences:
                        if seq2.source == gw.id:
                            stack.append(seq2.target)
                continue
        return results

    def find_all_downstream_activities(self, start_activity_id: str, include_events: bool = False) -> List:
        """시작 액티비티에서 도달 가능한 모든 하위 액티비티를 전개한다.

        '예정업무'(status=TODO) 사전 생성 전용이다.
        게이트웨이의 분기 중 하나가 종료 이벤트여도 나머지 분기(실제 태스크)를 계속 따라간다.
        find_next_activities 는 게이트웨이에 이벤트 분기가 하나라도 있으면 나머지 분기 확장을
        건너뛰므로(has_event 게이트), 배타 게이트웨이 뒤의 업무가 예정업무에서 통째로 누락된다.

        주의: 런타임 활성화(current_activity_ids / nextActivities) 용도로 쓰면 안 된다.
        배타 게이트웨이의 모든 분기를 반환하므로, 실행 중 분기가 동시에 활성화된다.
        그 경로는 기존대로 find_next_activities 를 사용해야 한다.
        """
        results: List = []
        visited: set = set()
        attached_visited: set = set()
        stack: List[str] = [seq.target for seq in self.sequences if seq.source == start_activity_id]

        while stack:
            node_id = stack.pop(0)
            if node_id in visited:
                continue
            visited.add(node_id)

            def _advance(from_id: str):
                for seq in self.sequences:
                    if seq.source == from_id and seq.target not in visited:
                        stack.append(seq.target)

            sub = self.find_sub_process_by_id(node_id)
            if sub:
                if sub not in results:
                    results.append(sub)
                self.process_attached_events(sub, results, include_events, attached_visited)
                _advance(node_id)
                continue

            act = self.find_activity_by_id(node_id)
            if act:
                if act not in results:
                    results.append(act)
                self.process_attached_events(act, results, include_events, attached_visited)
                _advance(node_id)
                continue

            node = self.find_gateway_by_id(node_id)
            if node:
                node_type = str(getattr(node, "type", "") or "").lower()
                if "endevent" in node_type:
                    # 종료 이벤트: 흐름의 끝이므로 더 진행하지 않는다.
                    if include_events and node not in results:
                        results.append(node)
                    continue
                if "event" in node_type:
                    # 시작/중간 이벤트: 액티비티는 아니지만 흐름은 이어진다.
                    if include_events and node not in results:
                        results.append(node)
                    _advance(node_id)
                    continue
                # 게이트웨이: 모든 분기를 따라간다.
                _advance(node_id)
                continue

        return results

    def find_near_next_activities(self, current_item_id: str, include_events: bool = True):
        results: List = []
        visited: set = set()

        def expand(node_id: str):
            if node_id in visited:
                return
            visited.add(node_id)

            sub = self.find_sub_process_by_id(node_id)
            if sub:
                if sub not in results:
                    results.append(sub)
                return

            act = self.find_activity_by_id(node_id)
            if act:
                if act not in results:
                    results.append(act)
                return

            # Event is represented as a gateway with 'event' in type
            ev = self.find_event_by_id(node_id)
            if ev and include_events:
                if ev not in results:
                    results.append(ev)
                return

            gw = self.find_gateway_by_id(node_id)
            if gw:
                # If it's an event and events are excluded, do not add but stop expanding
                if getattr(gw, "type", None) and "event" in gw.type and not include_events:
                    return
                # Traverse through the gateway to the next nodes
                for seq in self.sequences:
                    if seq.source == gw.id:
                        expand(seq.target)
                return

        # Start from direct outgoing edges of current item
        for seq in self.sequences:
            if seq.source == current_item_id:
                expand(seq.target)

        return results

    def find_next_sub_process(self, current_activity_id: str) -> Optional[SubProcess]:
        for sequence in self.sequences:
            if sequence.source == current_activity_id:
                source_id = sequence.target
                source_sub_process = self.find_sub_process_by_id(source_id)
                if source_sub_process:
                    return source_sub_process
        return None
    
    def find_target_containers(self, activity_id: str) -> List[str]:
        target_containers = []
        for sequence in self.sequences:
            if sequence.source == activity_id:
                target_containers.append(sequence.target)
        return target_containers
    
    def find_source_containers(self, activity_id: str) -> List[str]:
        source_containers = []
        for sequence in self.sequences:
            if sequence.target == activity_id:
                source_containers.append(sequence.source)
        return source_containers
    
    def find_end_activities(self) -> List[ProcessActivity]:
        """endEvent 로 들어오는 '모든' 시퀀스의 source 활동을 반환한다.

        여러 분기가 각자 endEvent 로 직접 진입할 수 있다(분기마다 마지막 활동이 다름).
        그러므로 진입 시퀀스가 몇 개든·정의 순서가 어떻든 그 source 활동들은 '모두'
        종료 활동이 될 수 있어야 한다. (첫 시퀀스 하나만 종료 활동으로 보면, 다른
        분기로 실행된 인스턴스는 영원히 RUNNING 으로 남는다.)
        source 가 게이트웨이면 그 게이트웨이로 들어오는 노드를 거슬러 올라가 해석한다.
        """
        end_ids = {
            g.id for g in self.gateways
            if "endevent" in str(getattr(g, "type", "") or "").lower()
        }
        if not end_ids:
            return []

        results: List[ProcessActivity] = []
        seen: set = set()

        def _collect_source(node_id: str, depth: int = 0):
            if not node_id or depth > 20:
                return
            act = self.find_activity_by_id(node_id)
            if act:
                if act.id not in seen:
                    seen.add(act.id)
                    results.append(act)
                return
            # 게이트웨이가 endEvent 바로 앞에 있으면, 그 게이트웨이로 들어오는 노드를
            # 거슬러 올라가 실제 활동을 종료 활동으로 삼는다.
            gw = self.find_gateway_by_id(node_id)
            if gw:
                for seq in self.sequences:
                    if seq.target == node_id:
                        _collect_source(seq.source, depth + 1)

        for seq in self.sequences:
            if seq.target in end_ids:
                _collect_source(seq.source)
        return results

    def find_end_activity(self) -> Optional[ProcessActivity]:
        """
        하위 호환용 — 종료 활동 중 하나를 반환한다.
        종료 활동이 여러 개일 수 있으므로(분기마다 endEvent 진입), 완료 판정 등
        '모든 분기'를 고려해야 하는 곳에서는 find_end_activities() 를 사용할 것.
        """
        end_activities = self.find_end_activities()
        return end_activities[0] if end_activities else None

    def find_activity_by_id(self, activity_id: str) -> Optional[ProcessActivity]:
        for activity in self.activities:
            if activity.id == activity_id:
                return activity
        return None
    
    def find_sub_process_by_id(self, sub_process_id: str) -> Optional[SubProcess]:
        for sub_process in self.subProcesses:
            if sub_process.id == sub_process_id:
                return sub_process
        return None
    
    def find_gateway_by_id(self, gateway_id: str) -> Optional[ProcessGateway]:
        for gateway in self.gateways:
            if gateway.id == gateway_id:
                return gateway
        return None
    
    def find_event_by_id(self, event_id: str) -> Optional[ProcessGateway]:
        for gateway in self.gateways:
            gateway_type = str(getattr(gateway, "type", "") or "").lower()
            if gateway.id == event_id and "event" in gateway_type:
                return gateway
        return None


    def find_immediate_prev_activities(self, activity_id: str) -> List[ProcessActivity]:
        """
        현재 액티비티의 바로 이전 액티비티들을 찾습니다.
        게이트웨이를 통과하는 경우 게이트웨이 이전의 액티비티를 찾습니다.

        Args:
            activity_id (str): 현재 액티비티의 ID

        Returns:
            List[ProcessActivity]: 바로 이전 액티비티들의 목록
        """
        prev_activities = []
        visited = set()  # 순환 참조 방지를 위한 방문 체크
        
        def find_prev_through_gateway(node_id: str):
            if node_id in visited:
                return
            visited.add(node_id)
            
            # 현재 노드로 들어오는 시퀀스 찾기
            incoming = [seq for seq in self.sequences if seq.target == node_id]
            
            for seq in incoming:
                source_id = seq.source
                
                # 시작 이벤트는 건너뛰기
                # (예전에는 id 에 'start_event' 라는 문자열이 들어있는지로 판단해서,
                #  'Event_11wqbo0' 처럼 이름이 다른 시작 이벤트는 걸러지지 않았다)
                if self._is_start_typed_node(source_id):
                    continue
                
                # 소스가 액티비티인 경우
                source_activity = self.find_activity_by_id(source_id)
                if source_activity:
                    if source_activity not in prev_activities:
                        prev_activities.append(source_activity)
                    continue
                
                # 소스가 게이트웨이인 경우
                source_gateway = self.find_gateway_by_id(source_id)
                if source_gateway:
                    # 게이트웨이로 들어오는 시퀀스 찾기
                    gateway_incoming = [seq for seq in self.sequences if seq.target == source_gateway.id]
                    for gw_seq in gateway_incoming:
                        gw_source = self.find_activity_by_id(gw_seq.source)
                        if gw_source and gw_source not in prev_activities:
                            prev_activities.append(gw_source)
        
        # 현재 액티비티로 들어오는 시퀀스 찾기
        current_incoming = [seq for seq in self.sequences if seq.target == activity_id]
        
        for sequence in current_incoming:
            source_id = sequence.source
            
            # 소스가 액티비티인 경우
            source_activity = self.find_activity_by_id(source_id)
            if source_activity:
                if source_activity not in prev_activities:
                    prev_activities.append(source_activity)
                continue
            
            # 소스가 게이트웨이인 경우
            source_gateway = self.find_gateway_by_id(source_id)
            if source_gateway:
                # 게이트웨이로 들어오는 시퀀스 찾기
                gateway_incoming = [seq for seq in self.sequences if seq.target == source_gateway.id]
                for gw_seq in gateway_incoming:
                    gw_source = self.find_activity_by_id(gw_seq.source)
                    if gw_source and gw_source not in prev_activities:
                        prev_activities.append(gw_source)
        
        return prev_activities
    
    def get_merged_outputs(self, activity_id: str) -> List[str]:
        merged_outputs: List[str] = []
        for sequence in self.sequences:
            if getattr(sequence, "source", None) == activity_id:
                next_target = getattr(sequence, "target", None)
                if not next_target:
                    continue
                for sequence1 in self.sequences:
                    if getattr(sequence1, "target", None) == next_target:
                        src = getattr(sequence1, "source", None)
                        if src:
                            merged_outputs.append(src)
        return list(dict.fromkeys(merged_outputs))
    
    def build_subprocess_definition(self, sub_process_id: str) -> "ProcessDefinition":
        from copy import deepcopy

        sp = self.find_sub_process_by_id(sub_process_id)
        if not sp:
            raise ValueError(f"SubProcess not found: {sub_process_id}")

        def is_event(t: str) -> bool:
            t = (t or "").lower()
            return "event" in t

        def collect_events(owner_id: str):
            seen = set()
            out = []
            for gw in self.gateways or []:
                if getattr(gw, "process", None) == owner_id and is_event(gw.type):
                    if gw.id and gw.id not in seen:
                        seen.add(gw.id)
                        out.append({
                            "id": gw.id,
                            "role": gw.role or "",
                            "type": gw.type,
                            "process": owner_id,
                            "properties": gw.properties if gw.properties is not None else "{}",
                            "description": gw.description or ""
                        })
            return out

        def collect_gateways(owner_id: str):
            seen = set()
            out = []
            for gw in self.gateways or []:
                if getattr(gw, "process", None) == owner_id and not is_event(gw.type):
                    if gw.id and gw.id not in seen:
                        seen.add(gw.id)
                        out.append({
                            "id": gw.id,
                            "name": gw.name or "",
                            "role": gw.role or "",
                            "type": gw.type,
                            "srcTrg": getattr(gw, "srcTrg", None),
                            "process": owner_id,
                            "condition": gw.condition or {},
                            "properties": gw.properties if gw.properties is not None else "{}",
                            "description": gw.description or ""
                        })
            return out

        def seq_to_dict(s):
            return {
                "id": s.id,
                "source": s.source,
                "target": s.target,
                "condition": s.condition if s.condition is not None else "",
                "properties": s.properties if s.properties is not None else "{}"
            }

        def act_to_dict(owner_id: str, a):
            pa = self.find_activity_by_id(a.id)
            def prefer(parent, child):
                return parent if parent not in (None, [], "") else child
            def prefer_list(parent_list, child_list):
                return parent_list if parent_list else (child_list or [])
            return {
                "id": a.id,
                "name": prefer(getattr(pa, "name", None) if pa else None, a.name),
                "role": prefer(getattr(pa, "role", None) if pa else None, a.role),
                "tool": prefer(getattr(pa, "tool", None) if pa else None, a.tool),
                "type": prefer(getattr(pa, "type", None) if pa else None, a.type),
                "process": owner_id,
                "duration": prefer(getattr(pa, "duration", None) if pa else None, a.duration),
                "agentMode": prefer(getattr(pa, "agentMode", None) if pa else None, a.agentMode),
                "inputData": prefer_list(getattr(pa, "inputData", None) if pa else None, a.inputData or []),
                "outputData": prefer_list(getattr(pa, "outputData", None) if pa else None, a.outputData or []),
                "properties": (prefer(getattr(pa, "properties", "{}") if pa else "{}", a.properties) or "{}"),
                "description": prefer(getattr(pa, "description", None) if pa else None, a.description),
                "instruction": prefer(getattr(pa, "instruction", None) if pa else None, a.instruction),
                "orchestration": prefer(getattr(pa, "orchestration", None) if pa else None, a.orchestration),
                "attachedEvents": prefer_list(getattr(pa, "attachedEvents", None) if pa else None, a.attachedEvents or [])
            }

        def sanitize_list(objs):
            res = []
            for x in objs or []:
                if hasattr(x, "dict"):
                    res.append(x.dict())
                else:
                    res.append(deepcopy(x))
            return res

        def build_children(owner_sp) -> dict:
            model = owner_sp.children if hasattr(owner_sp, "children") else None
            if model is None:
                return {
                    "data": [],
                    "roles": [],
                    "events": collect_events(owner_sp.id),
                    "gateways": collect_gateways(owner_sp.id),
                    "sequences": [],
                    "activities": [],
                    "subProcesses": [],
                    "processDefinitionId": owner_sp.id,
                    "processDefinitionName": owner_sp.name or owner_sp.id,
                    "description": ""
                }

            data = sanitize_list(getattr(model, "data", []))
            roles = sanitize_list(getattr(model, "roles", []))
            events = collect_events(owner_sp.id)
            gateways = collect_gateways(owner_sp.id)
            sequences = [seq_to_dict(s) for s in (getattr(model, "sequences", []) or [])]
            activities = [act_to_dict(owner_sp.id, a) for a in (getattr(model, "activities", []) or [])]
            sub_procs = []
            for s in getattr(model, "subProcesses", []) or []:
                child_dict = build_children(s)
                sub_procs.append({
                    "id": s.id,
                    "name": s.name,
                    "role": s.role,
                    "type": s.type,
                    "process": owner_sp.id,
                    "attachedEvents": s.attachedEvents,
                    "properties": s.properties,
                    "duration": s.duration,
                    "srcTrg": s.srcTrg,
                    "children": child_dict
                })
            return {
                "data": data,
                "roles": roles,
                "events": events,
                "gateways": gateways,
                "sequences": sequences,
                "activities": activities,
                "subProcesses": sub_procs,
                "processDefinitionId": getattr(model, "processDefinitionId", None) or owner_sp.id,
                "processDefinitionName": getattr(model, "processDefinitionName", None) or (owner_sp.name or owner_sp.id),
                "description": getattr(model, "description", None) or ""
            }

        child = build_children(sp)
        out = {
            "data": child.get("data", []),
            "roles": child.get("roles", []),
            "events": child.get("events", []),
            "version": None,
            "gateways": child.get("gateways", []),
            "sequences": child.get("sequences", []),
            "activities": child.get("activities", []),
            "description": child.get("description", ""),
            "subProcesses": child.get("subProcesses", []),
            "processDefinitionId": child.get("processDefinitionId"),
            "processDefinitionName": child.get("processDefinitionName")
        }
        return load_process_definition(out)


        if synthesize_when_empty:
            owner = sp.id
            start_id = f"{owner}__start"
            end_id = f"{owner}__end"
            child = {
                "data": [],
                "roles": [],
                "events": [
                    {"id": start_id, "role": role_name, "type": "startEvent", "process": owner, "properties": "{}", "description": ""},
                    {"id": end_id, "role": role_name, "type": "endEvent", "process": owner, "properties": "{}", "description": ""},
                ],
                "gateways": [],
                "sequences": [{"id": f"{owner}__seq", "source": start_id, "target": end_id, "condition": "", "properties": "{}"}],
                "activities": [],
                "subProcesses": [],
                "description": "",
                "processDefinitionId": owner,
                "processDefinitionName": sp.name or owner,
            }
        else:
            child = {
                "data": [],
                "roles": [],
                "events": [],
                "version": None,
                "gateways": [],
                "sequences": [],
                "activities": [],
                "subProcesses": [],
                "description": "",
                "processDefinitionId": sp.id,
                "processDefinitionName": sp.name or sp.id,
            }
        return load_process_definition(child)






def load_process_definition(definition_json: dict) -> ProcessDefinition:
    # Events를 게이트웨이 리스트에 추가
    #
    # [중요] 전달받은 definition_json 을 변형하면 안 된다.
    # 예전에는 definition_json['gateways'] 에 직접 append 했는데, 호출부가 같은 dict 로
    # 이 함수를 두 번 이상 호출하면 events 가 gateways 에 중복 누적됐다.
    # (한 워크아이템 처리 중 이 함수는 3~4번 호출된다. 매번 새로 조회할 때는 드러나지 않다가,
    #  정의 조회를 캐시하자 같은 dict 를 공유하게 되어 중복이 발생했다.)
    # 중복 이벤트는 게이트웨이 분기 판정을 망가뜨려 다음 액티비티가 잘못 정해진다.
    if isinstance(definition_json, dict) and 'events' in definition_json:
        definition_json = dict(definition_json)  # 얕은 복사 — 원본 보호
        merged_gateways = list(definition_json.get('gateways') or [])
        for event in definition_json['events']:
            gateway = {
                'id': event['id'],
                'name': event.get('name', ''),
                'role': event.get('role', ''),
                'type': event['type'],
                'process': event.get('process', ''),
                'condition': event.get('condition', {}),
                'properties': event.get('properties', '{}'),
                'description': event.get('description', ''),
                'srcTrg': None
            }
            merged_gateways.append(gateway)
        definition_json['gateways'] = merged_gateways

    process_def = ProcessDefinition(**definition_json)
    
    # srcTrg 설정
    for sequence in process_def.sequences:
        # 타겟 액티비티 찾기
        target_activity = next((activity for activity in process_def.activities if activity.id == sequence.target), None)
        if target_activity:
            target_activity.srcTrg = sequence.source
            continue
            
        # 타겟 게이트웨이 찾기
        target_gateway = next((gateway for gateway in process_def.gateways if gateway.id == sequence.target), None)
        if target_gateway:
            target_gateway.srcTrg = sequence.source
            
    return process_def

# Example usage
if __name__ == "__main__":
    json_str = '{"processDefinitionName": "Example Process", "processDefinitionId": "example_process", "description": "제 프로세스 설명", "data": [{"name": "example data", "description": "example data description", "type": "Text"}], "roles": [{"name": "example role", "resolutionRule": "example rule"}], "activities": [{"name": "example activity", "id": "example_activity", "type": "ScriptActivity", "description": "activity description", "instruction": "activity instruction", "role": "example role", "inputData": [{"name": "example input data"}], "outputData": [{"name": "example output data"}], "checkpoints":["checkpoint 1"], "pythonCode": "import smtplib\\nfrom email.mime.multipart import MIMEMultipart\\nfrom email.mime.text import MIMEText\\n\\nsmtp = smtplib.SMTP(\'smtp.gmail.com\', 587)\\nsmtp.starttls()\\nsmtp.login(\'jinyoungj@gmail.com\', \'raqw nmmn xuuc bsyi\')\\n\\nmsg = MIMEMultipart()\\nmsg[\'Subject\'] = \'Test mail\'\\nmsg.attach(MIMEText(\'This is a test mail.\'))\\n\\nsmtp.sendmail(\'jinyoungj@gmail.com\', \'ohsy818@gmail.com\', msg.as_string())\\nsmtp.quit()"}], "sequences": [{"source": "activity_id_1", "target": "activity_id_2"}]}'
    process_definition = load_process_definition(json_str)
    print(process_definition.processDefinitionName)

    current_dir = Path(__file__).parent

    from code_executor import execute_python_code

    for activity in process_definition.activities:
        if activity.type == "ScriptActivity":
            print(activity)
            execute_python_code(activity.pythonCode, current_dir)
            output = execute_python_code(activity.pythonCode, current_dir)
            print(output)
    # End Generation Here

class UIDefinition(BaseModel):
    id: str
    html: str
    proc_def_id: Optional[str] = None
    activity_id: Optional[str] = None
    fields_json: Optional[List[Dict[str, Any]]] = None