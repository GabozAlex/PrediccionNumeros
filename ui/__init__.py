import lotto_activo
import la_granjita
import selva_plus
import lotto_rd_int
import lotto_activo_rd
import lotto_activo_unificado

LOTTERY_MODULES = {
    'Lotto Activo': lotto_activo,
    'La Granjita': la_granjita,
    'Selva Plus': selva_plus,
    'Lotto Activo Rd Int': lotto_rd_int,
    'Lotto Activo RD': lotto_activo_rd,
    'Lotto Activo Unificado': lotto_activo_unificado,
}

from ui.main import main
from ui.app import AppController

__all__ = ['LOTTERY_MODULES', 'main', 'AppController']
