from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import rdMolDescriptors

def display_smiles_grid(smiles_list, mols_per_row=10, subImgSize=(200,200)):

    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    # mols = [Chem.AddHs(m) for m in mols if m is not None] # 去除转换失败的 None
    # formula = [rdMolDescriptors.CalcMolFormula(m) for m in mols if m is not None else 'Invalid']
    formula = [ rdMolDescriptors.CalcMolFormula(m) if m is not None else 'Invalid' for m in mols ]
    if not mols:
        print("No valid molecules to display.")
        return None

    # 2. 生成图片对象
    img = Draw.MolsToGridImage(
        mols, 
        molsPerRow=mols_per_row, 
        subImgSize=subImgSize, # 每个分子的尺寸
        # legends=[str(i)+'. '+formula[i] for i in range(len(mols))], # 可选：显示索引
        useSVG=True,
        returnPNG=False  # 返回 PIL Image 对象，而不是二进制数据
    )
    
    # 3. 直接返回图片对象，Notebook 会自动渲染显示
    return img