"""Model to handle scDNA-seq data only."""
from inscite_py import SingleCellData, ClonalStructure

@dataclass()
class SingleCellModel:
    """Inference from and simulation of scDNA-seq data"""
    single_cell_data: SingleCellData = None
    clonal_structure: ClonalStructure = None

    def __post_init__(self):
        if self.single_cell_data is None and self.clonal_structure is None:
            raise ValueError("Please provide either single_cell_data or clonal_structure for the SingleCellModel.")
        
    def assign_cells_by_max_likelihood(sc: SingleCellData, structure: ClonalStructure, model) -> None:
    raise NotImplementedError("Define a likelihood model first, and resolve how .")


@dataclass()
class C: