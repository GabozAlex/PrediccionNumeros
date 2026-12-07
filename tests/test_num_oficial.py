"""El número que se muestra debe ser el del ticket, no el interno.

Ballena es 00 en el ticket (interno 37) y Delfín es 37 (interno 0). Si se
imprime el interno, el usuario marca el animal equivocado en la jugada.
"""

from utils import ANIMAL_A_NUM_OFICIAL, NUM_OFICIAL_A_ANIMAL


def test_ballena_y_delfin_usan_el_numero_oficial():
    assert ANIMAL_A_NUM_OFICIAL['BALLENA'] == 0
    assert ANIMAL_A_NUM_OFICIAL['DELFIN'] == 37
    assert NUM_OFICIAL_A_ANIMAL[0] == 'BALLENA'
    assert NUM_OFICIAL_A_ANIMAL[37] == 'DELFIN'


def test_el_resto_no_cambia():
    assert ANIMAL_A_NUM_OFICIAL['CIEMPIES'] == 3
    assert ANIMAL_A_NUM_OFICIAL['GATO'] == 11
    assert ANIMAL_A_NUM_OFICIAL['COCHINO'] == 20
    assert ANIMAL_A_NUM_OFICIAL['CEBRA'] == 23
    assert ANIMAL_A_NUM_OFICIAL['PERRO'] == 27
