from __future__ import annotations

from dataclasses import dataclass

from research_lab.types import TokenStage


@dataclass(frozen=True)
class StageGate:
    stage: TokenStage
    requires_approval: bool = False


class AdaptiveStageScheduler:
    order: tuple[StageGate, ...] = (
        StageGate(TokenStage.SANITY_2M, requires_approval=False),
        StageGate(TokenStage.SMOKE_20M, requires_approval=False),
        StageGate(TokenStage.PILOT_100M, requires_approval=False),
        StageGate(TokenStage.CONTENDER_300M, requires_approval=False),
        StageGate(TokenStage.PROMOTION_1B, requires_approval=True),
    )

    def iter_stages(self, approve_1b: bool) -> list[TokenStage]:
        stages: list[TokenStage] = []
        for gate in self.order:
            if gate.requires_approval and not approve_1b:
                break
            stages.append(gate.stage)
        return stages

    def next_stage(self, current: TokenStage, approve_1b: bool) -> TokenStage | None:
        found = False
        for gate in self.order:
            if found:
                if gate.requires_approval and not approve_1b:
                    return None
                return gate.stage
            if gate.stage == current:
                found = True
        return None
