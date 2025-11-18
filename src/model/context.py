from dataclasses import dataclass

@dataclass
class Ctx:
    h2_pipes_out: dict
    h2_out: dict
    h2_pipes_in: dict
    h2_in: dict
    ch4_pipes_out: dict
    ch4_pipes_in: dict
    ch4_out: dict
    ch4_in: dict
    bonny_id: int
