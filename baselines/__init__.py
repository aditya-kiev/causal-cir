from .simclr import SimCLR
from .simclr_marginal import SimCLRMarginalHSIC
from .resid_cov import ResidCov
from .barlow_twins import BarlowTwins
from .vicreg import VICReg
from .circe import CIRCE

__all__ = ['SimCLR', 'SimCLRMarginalHSIC', 'ResidCov', 'BarlowTwins', 'VICReg', 'CIRCE']
