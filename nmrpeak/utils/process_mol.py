
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, AllChem, rdmolfiles
import warnings
import io
import contextlib

from multiprocessing import Pool
from tqdm import tqdm

def is_monotonic_decreasing(arr):
    return np.all(np.diff(arr) <= 0)

def count_chiral_centers(mol):
    return len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))

def smi2mol(smi, add_hs=True):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")  # 捕获所有警告
            mol = Chem.MolFromSmiles(smi, sanitize=False)  
            Chem.SanitizeMol(mol)
            if add_hs and mol is not None:
                mol = Chem.AddHs(mol)
            Chem.SanitizeMol(mol)
            if len(w) > 0:  # 如果有警告，返回 None
                # print("w", w)
                return None
            return mol
    except Exception as e:
        # print("e", e)
        return None

def has_radical(mol):
    return any(atom.GetNumRadicalElectrons() > 0 for atom in mol.GetAtoms())

def has_isotope(mol):
    return any(atom.GetIsotope() != 0 for atom in mol.GetAtoms())

def is_valid_smiles(smi):
    return '*' not in smi and '.' not in smi

def is_valid_molecule(mol):
    return not (has_radical(mol) or has_isotope(mol))


def check_element(mol, allowed_atoms=None):
    if allowed_atoms is None:
        return True
    return all(atom.GetSymbol() in allowed_atoms for atom in mol.GetAtoms())


def mol2atoms(mol):
    try:
        atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
        if len(atoms) == 0:
            return None
        return atoms
    except:
        return None

     
def mol2coords(mol, seed=42, mode='fast', filter_warning=True):
    '''
    Convert a molecule to 3D coordinates, optionally filtering molecules with RDKit warnings (e.g., UFFTYPER issues).

    :param mol: RDKit molecule object.
    :param seed: Random seed for conformer generation.
    :param mode: 'fast' or 'heavy' mode for embedding.
    :param filter_warning: If True, filter out molecules with UFFTYPER or similar warnings.
    :return: Coordinates (np.ndarray) or None if failed or filtered.
    '''
    stderr_buffer = io.StringIO()

    # Redirect stderr to catch RDKit warnings
    with contextlib.redirect_stderr(stderr_buffer):
        try:
            # will random generate conformer with seed equal to -1. else fixed random seed.
            res = AllChem.EmbedMolecule(mol, randomSeed=seed)
            
            if filter_warning:
                stderr_output = stderr_buffer.getvalue()
            if 'UFFTYPER' in stderr_output:
                return None
            
            if res == 0:
                try:
                    # some conformer can not use MMFF optimize
                    AllChem.MMFFOptimizeMolecule(mol)
                    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
                except:
                    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
            ## for fast test... ignore this ###
            elif res == -1 and mode == 'heavy':
                AllChem.EmbedMolecule(mol, maxAttempts=5000, randomSeed=seed)
                try:
                    # some conformer can not use MMFF optimize
                    AllChem.MMFFOptimizeMolecule(mol)
                    coordinates = mol.GetConformer().GetPositions().astype(np.float32)
                except:
                    AllChem.Compute2DCoords(mol)
                    coordinates_2d = mol.GetConformer().GetPositions().astype(np.float32)
                    coordinates = coordinates_2d
            else:
                return None
        except:
            return None

    return coordinates

def mol2conf(mol):
    atoms = mol2atoms(mol)
    coordinates = mol2coords(mol)
    return atoms, coordinates


def get_molecules_conf(smiles_list):
    RDLogger.DisableLog('rdApp.*')
    warnings.filterwarnings('ignore')

    valid_mask = []
    mol_list = []
    atoms_list = []
    coords_list = []
    invalid_atoms = ['[UNK]']
    invalid_coords = np.array([[0.0, 0.0, 0.0]])

    # Convert SMILES to molecules using multiprocessing
    with Pool() as pool:
        for result in tqdm(pool.imap(smi2mol, smiles_list), total=len(smiles_list), desc="SMILES → mol"):
            mol_list.append(result)

    # Generate atomic coordinates and atom types
    with Pool() as pool:
        for atoms, coords in tqdm(pool.imap(mol2conf, mol_list), total=len(mol_list), desc="mol → conf"):
            if coords is not None:
                atoms_list.append(atoms)
                coords_list.append(coords)
                valid_mask.append(1)
            else:
                atoms_list.append(invalid_atoms)
                coords_list.append(invalid_coords)
                valid_mask.append(0)

    mol_conf = []
    for i in range(len(smiles_list)):
        ret = {}
        ret['smiles'] = smiles_list[i]
        ret['valid'] = valid_mask[i]
        ret['atoms'] = atoms_list[i]
        ret['coordinates'] = coords_list[i]
        mol_conf.append(ret)
    
    return mol_conf
