import torch
import numpy as np
from functools import lru_cache
from unicore.data import BaseWrapperDataset


class NmrDataset(BaseWrapperDataset):
    def __init__(self,
            atoms_dataset,
            spectrum_dataset,
            index_dataset,
            c_spectrum_min_scale=-20,
            c_spectrum_max_scale=250,
            c_resolution=0.1,
            h_spectrum_min_scale=-1,
            h_spectrum_max_scale=13,
            h_resolution=0.05,
            merge_c_equivalent_spectra=True,
            jitter=True,
    ):
        super(NmrDataset, self).__init__(atoms_dataset)
        self.atoms_dataset = atoms_dataset
        self.spectrum_dataset = spectrum_dataset
        self.index_dataset = index_dataset
        self.c_spectrum_min_scale = c_spectrum_min_scale
        self.c_spectrum_max_scale = c_spectrum_max_scale
        self.c_resolution = c_resolution
        self.h_spectrum_min_scale = h_spectrum_min_scale
        self.h_spectrum_max_scale = h_spectrum_max_scale
        self.h_resolution = h_resolution
        self.merge_c_equivalent_spectra = merge_c_equivalent_spectra
        self.jitter = jitter

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    def jitter(self, value, jitter_range: float=0.2):
        jitter_value = np.random.uniform(-jitter_range, +jitter_range)
        return value + jitter_value

    def process_c_spectrum(self, atoms, spectrum, index_data):
        # 1. 找到 atoms 中等于 "C" 且 index_dataset 对应位置为 1 的位置
        atoms_array = np.array(atoms)
        index_array = np.array(index_data)

        # 找到满足条件的位置
        c_indices = np.where((atoms_array == "C") & (index_array == 1))[0]

        # 2. 提取这些位置在 spectrum_dataset 中的谱值
        c_spectrum_values = spectrum[c_indices]
        if self.merge_c_equivalent_spectra > 0:
            c_spectrum_values = np.unique(c_spectrum_values)

        if self.jitter:
            c_spectrum_values = np.array([self.jitter(v) for v in c_spectrum_values])

        # 3. 计算桶的数量
        num_buckets = np.ceil(
            (self.c_spectrum_max_scale - self.c_spectrum_min_scale) / self.c_resolution
        ).astype(int)

        # 4. 将谱值映射到桶索引
        # 先标准化到 [0, num_buckets)
        bucket_indices = (c_spectrum_values - self.c_spectrum_min_scale) / self.c_resolution

        # 截断到合法范围 [0, num_buckets - 1]
        bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)

        # 转换为整数索引
        bucket_indices = np.floor(bucket_indices + 0.5).astype(int)

        # remove the sort
        bucket_indices.sort()
        tokens = np.array(['C_'+str(indices) for indices in bucket_indices])
        return tokens

    def process_h_spectrum(self, atoms, spectrum, index_data):
        # 1. 找到 atoms 中等于 "H" 且 index_dataset 对应位置为 1 的位置
        atoms_array = np.array(atoms)
        index_array = np.array(index_data)

        # 找到满足条件的位置
        h_indices = np.where((atoms_array == "H") & (index_array == 1))[0]

        # 2. 提取这些位置在 spectrum_dataset 中的谱值
        h_spectrum_values = spectrum[h_indices]

        # 3. 计算桶的数量
        num_buckets = np.ceil(
            (self.h_spectrum_max_scale - self.h_spectrum_min_scale) / self.h_resolution
        ).astype(int)

        # 4. 将谱值映射到桶索引
        # 先标准化到 [0, num_buckets)
        bucket_indices = (h_spectrum_values - self.h_spectrum_min_scale) / self.h_resolution

        # 截断到合法范围 [0, num_buckets - 1]
        bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)

        # 转换为整数索引
        bucket_indices = np.floor(bucket_indices + 0.5).astype(int)

        # remove the sort
        bucket_indices.sort()
        tokens = np.array(['H_'+str(indices) for indices in bucket_indices])
        return tokens

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        # import pdb; pdb.set_trace()
        atoms = self.atoms_dataset[index]
        spectrum = self.spectrum_dataset[index]
        index_data = self.index_dataset[index]

        if isinstance(atoms, list):
            atoms = np.array(atoms)
        if isinstance(spectrum, list):
            spectrum = np.array(spectrum)
        if isinstance(index_data, list):
            index_data = np.array(index_data)

        # print ("atoms...", index, atoms)
        # print ("spectrum", index, spectrum)
        # print ("index_data", index, index_data)

        c_tokens = self.process_c_spectrum(atoms, spectrum, index_data)
        h_tokens = self.process_h_spectrum(atoms, spectrum, index_data)

        # print ("post proces spectrum...", index, np.concatenate((c_tokens, h_tokens)))
        # print ("post proces spectrum...", index, np.concatenate((c_tokens, h_tokens)).shape, sum(index_data), len(atoms))

        return np.concatenate((c_tokens, h_tokens))
        # return c_tokens

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)


from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

class FormulaDataset(BaseWrapperDataset):
    def __init__(self, dataset, smiles_name):
        super(FormulaDataset, self).__init__(dataset)
        self.dataset = dataset
        self.smi = smiles_name

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    def __len__(self):
        return len(self.dataset)

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        smiles = self.dataset[idx][self.smi]
        mol = Chem.MolFromSmiles(smiles)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        # print ("formula...", idx, formula)
        return formula


class ConcatDataset(BaseWrapperDataset):
    def __init__(self, dataset_list):
        super(ConcatDataset, self).__init__(dataset_list[0])
        self.dataset_list = dataset_list

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    def __len__(self):
        return len(self.dataset_list[0])

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        concat_list = []
        # print ("debug...", idx, len(self.dataset_list))
        for subidx, dataset in enumerate(self.dataset_list):
            # print ("concat...", idx, subidx, self.dataset_list[subidx][idx])
            concat_list.append(dataset[idx])
        return torch.cat(concat_list, dim=0)

class RemoveSmilesHDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super(RemoveSmilesHDataset, self).__init__(dataset)
        self.dataset = dataset

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    def __len__(self):
        return len(self.dataset)

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        smi = self.dataset[idx]
        mol = Chem.MolFromSmiles(smi)
        smi_noh = Chem.MolToSmiles(mol)
        return smi_noh


class NmrTypeDataset(BaseWrapperDataset):
    def __init__(self,
            atoms_dataset,
            spectrum_dataset,
            index_dataset,
            nH_dataset,
            J_value_dataset,
            H_type_dataset,
            # c_spectrum_min_scale=-20,
            c_spectrum_min_scale=-50,
            # c_spectrum_max_scale=250,
            c_spectrum_max_scale=300,
            c_resolution=0.1,
            # h_spectrum_min_scale=-1,
            h_spectrum_min_scale=-3,
            # h_spectrum_max_scale=13,
            h_spectrum_max_scale=17,
            h_resolution=0.05,
            merge_c_equivalent_spectra=True,
            jitter=True,
    ):
        super(NmrTypeDataset, self).__init__(atoms_dataset)
        self.atoms_dataset = atoms_dataset
        self.spectrum_dataset = spectrum_dataset
        self.index_dataset = index_dataset
        self.nH_dataset = nH_dataset
        self.J_value_dataset = J_value_dataset
        self.H_type_dataset = H_type_dataset

        self.c_spectrum_min_scale = c_spectrum_min_scale
        self.c_spectrum_max_scale = c_spectrum_max_scale
        self.c_resolution = c_resolution
        self.h_spectrum_min_scale = h_spectrum_min_scale
        self.h_spectrum_max_scale = h_spectrum_max_scale
        self.h_resolution = h_resolution
        self.merge_c_equivalent_spectra = merge_c_equivalent_spectra
        self.jitter = jitter

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    def jitter(self, value, jitter_range: float=0.2):
        jitter_value = np.random.uniform(-jitter_range, +jitter_range)
        return value + jitter_value

    def process_c_spectrum(self, atoms, spectrum, index_data):
        # 1. 找到 atoms 中等于 "C" 且 index_dataset 对应位置为 1 的位置
        atoms_array = np.array(atoms)
        index_array = np.array(index_data)

        # 找到满足条件的位置
        c_indices = np.where((atoms_array == "C") & (index_array == 1))[0]

        # 2. 提取这些位置在 spectrum_dataset 中的谱值
        c_spectrum_values = spectrum[c_indices]
        if self.merge_c_equivalent_spectra > 0:
            c_spectrum_values = np.unique(c_spectrum_values)

        if self.jitter:
            c_spectrum_values = np.array([self.jitter(v) for v in c_spectrum_values])

        # 3. 计算桶的数量
        num_buckets = np.ceil(
            (self.c_spectrum_max_scale - self.c_spectrum_min_scale) / self.c_resolution
        ).astype(int)

        # 4. 将谱值映射到桶索引
        # 先标准化到 [0, num_buckets)
        bucket_indices = (c_spectrum_values - self.c_spectrum_min_scale) / self.c_resolution

        # 截断到合法范围 [0, num_buckets - 1]
        bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)

        # 转换为整数索引
        bucket_indices = np.floor(bucket_indices + 0.5).astype(int)

        # remove the sort
        bucket_indices.sort()
        tokens = np.array(['C_'+str(indices) for indices in bucket_indices])
        return tokens

    def process_h_spectrum(self, atoms, spectrum, index_data, H_type=None, J_value=None, nH=None):
        # 1. 找到 atoms 中等于 "H" 且 index_dataset 对应位置为 1 的位置
        atoms_array = np.array(atoms)
        index_array = np.array(index_data)
        H_type_array = np.array(H_type)
        J_value_array = np.array(J_value)
        nH_array = np.array(nH)

        # 找到满足条件的位置
        h_indices = np.where((atoms_array == "H") & (index_array == 1))[0]

        # 2. 提取这些位置在 spectrum_dataset 中的谱值
        h_spectrum_values = spectrum[h_indices]

        # 3. 计算桶的数量
        num_buckets = np.ceil(
            (self.h_spectrum_max_scale - self.h_spectrum_min_scale) / self.h_resolution
        ).astype(int)

        # 4. 将谱值映射到桶索引
        # 先标准化到 [0, num_buckets)
        bucket_indices = (h_spectrum_values - self.h_spectrum_min_scale) / self.h_resolution

        # 截断到合法范围 [0, num_buckets - 1]
        bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)

        # 转换为整数索引
        bucket_indices = np.floor(bucket_indices + 0.5).astype(int)

        # remove the sort
        bucket_indices.sort()
        tokens = np.array(['H_'+str(indices) for indices in bucket_indices])

        def process_nH(nH_array, h_indices):
            nH_values = nH_array[h_indices]
            nH_tokens = np.array([str(value)+'H' for value in nH_values])
            return nH_tokens

        def process_Htype(H_type_array, h_indices):
            h_type_values = H_type_array[h_indices]
            h_type_tokens = np.array(['T_' + value.replace(' ', '_') for value in h_type_values])
            return h_type_tokens

        def round_to_half(x):
            return round(round(x * 2) / 2, 1)

        def process_jvalue(J_value_array, h_indices):
            J_values = J_value_array[h_indices]
            J_value_tokens = []
            for value in J_values:
                if value is None:
                    current_token = ['J_None']
                    J_value_tokens.append(current_token)
                else:
                    current_token = [round_to_half(float(item)) for item in value.split('_') if item]
                    current_token = ['J_' + str(item) for item in current_token]
                    J_value_tokens.append(current_token)
            return J_value_tokens

        h_type_tokens = process_Htype(H_type_array, h_indices)
        nH_tokens = process_nH(nH_array, h_indices)
        j_value_tokens = process_jvalue(J_value_array, h_indices)

        combined_token = []
        # 8.04 7.99 t 1H J 5.13
        for idx in range(len(h_indices)):
            combined_token.append(tokens[idx])
            combined_token.append(h_type_tokens[idx])
            combined_token.append(nH_tokens[idx])
            combined_token.extend(j_value_tokens[idx])

        return np.array(combined_token)

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        atoms = self.atoms_dataset[index]
        spectrum = self.spectrum_dataset[index]
        index_data = self.index_dataset[index]

        if self.H_type_dataset is not None:
            H_type = self.H_type_dataset[index]
        else:
            H_type = None
        if self.J_value_dataset is not None:
            J_value = self.J_value_dataset[index]
        else:
            J_value = None
        if self.nH_dataset is not None:
            nH = self.nH_dataset[index]
        else:
            nH = None

        if isinstance(atoms, list):
            atoms = np.array(atoms)
        if isinstance(spectrum, list):
            spectrum = np.array(spectrum)
        if isinstance(index_data, list):
            index_data = np.array(index_data)

        c_tokens = self.process_c_spectrum(atoms, spectrum, index_data)
        h_tokens = self.process_h_spectrum(atoms, spectrum, index_data, H_type, J_value, nH)

        return np.concatenate((c_tokens, h_tokens))

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)

import re

class ParseFormulaDataset(BaseWrapperDataset):
    def __init__(self, dataset):
        super(ParseFormulaDataset, self).__init__(dataset)
        self.dataset = dataset

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    def __len__(self):
        return len(self.dataset)

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        formula = self.dataset[idx]
        parsed_formula = self.parse_molecular_formula(formula)
        parsed_formula = [f'F_{str(i)}' for i in parsed_formula]
        return parsed_formula

    def parse_molecular_formula(self, formula):
        pattern = r'([A-Z][a-z]?)(\d*)'
        matches = re.findall(pattern, formula)
        result = []
        for element, count in matches:
            count = int(count) if count else 1
            result.append(element)
            if count > 1:
                result.append(count)
        return result


class NormNmrDataset:
    def __init__(
    self,
    dataset,
    use_cnmr = True,
    use_hnmr = True,
    ):
        self.dataset = dataset
        # print(self.dataset[0])
        # for i, item in enumerate(self.dataset):
        #     break
        self.use_cnmr = use_cnmr
        self.use_hnmr = use_hnmr
        self.index_list = []
        if self.use_hnmr and not self.use_cnmr:
            for i, item in enumerate(self.dataset):
                if item['h_nmr_peaks'] is not None:
                    self.index_list.append(i)
        elif not self.use_hnmr and self.use_cnmr:
            for i, item in enumerate(self.dataset):
                if item['c_nmr_peaks'] is not None:
                    self.index_list.append(i)
        elif self.use_hnmr and self.use_cnmr:
            for i, item in enumerate(self.dataset):
                if item['c_nmr_peaks'] is not None and item['h_nmr_peaks'] is not None:
                    self.index_list.append(i)
        else:
            raise ValueError("At least one of `use_hnmr` or `use_cnmr` must be True.")

    def __len__(self):
        return len(self.index_list)

    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        index = self.index_list[idx]
        return self.dataset[index]

class NormNmrTypeDataset(BaseWrapperDataset):
    def __init__(self,
            nmr_dataset,
            use_cnmr=True,
            use_hnmr=True,
            use_nh=True,
            use_jvalue=True,
            use_htype=True,
            # c_spectrum_min_scale=-20,
            c_spectrum_min_scale=-50,
            # c_spectrum_max_scale=250,
            c_spectrum_max_scale=300,
            c_resolution=0.1,
            # h_spectrum_min_scale=-1,
            h_spectrum_min_scale=-3,
            # h_spectrum_max_scale=13,
            h_spectrum_max_scale=17,
            h_resolution=0.05,
            merge_c_equivalent_spectra=True,
            jitter=True,
    ):
        super().__init__(nmr_dataset)
        self.nmr_dataset = nmr_dataset
        self.use_cnmr = use_cnmr
        self.use_hnmr = use_hnmr
        self.use_nh = use_nh
        self.use_jvalue = use_jvalue
        self.use_htype = use_htype

        self.c_spectrum_min_scale = c_spectrum_min_scale
        self.c_spectrum_max_scale = c_spectrum_max_scale
        self.c_resolution = c_resolution
        self.h_spectrum_min_scale = h_spectrum_min_scale
        self.h_spectrum_max_scale = h_spectrum_max_scale
        self.h_resolution = h_resolution
        self.merge_c_equivalent_spectra = merge_c_equivalent_spectra
        self.jitter = jitter

    def set_epoch(self, epoch, **unused):
        super().set_epoch(epoch)
        self.epoch = epoch

    def random_jitter(self, value, jitter_range: float=0.2):
        jitter_value = np.random.uniform(-jitter_range, +jitter_range)
        return value + jitter_value

    def process_c_spectrum(self, c_spectrum_values):
        # # 1. 找到 atoms 中等于 "C" 且 index_dataset 对应位置为 1 的位置
        # atoms_array = np.array(atoms)
        # index_array = np.array(index_data)

        # # 找到满足条件的位置
        # c_indices = np.where((atoms_array == "C") & (index_array == 1))[0]

        # # 2. 提取这些位置在 spectrum_dataset 中的谱值
        # c_spectrum_values = spectrum[c_indices]
        c_spectrum_values = np.array(c_spectrum_values)

        if self.merge_c_equivalent_spectra > 0:
            c_spectrum_values = np.unique(c_spectrum_values)
        if self.jitter:
            c_spectrum_values = np.array([self.random_jitter(v) for v in c_spectrum_values])

        # 3. 计算桶的数量
        num_buckets = np.ceil(
            (self.c_spectrum_max_scale - self.c_spectrum_min_scale) / self.c_resolution
        ).astype(int)

        # 4. 将谱值映射到桶索引
        # 先标准化到 [0, num_buckets)
        bucket_indices = (c_spectrum_values - self.c_spectrum_min_scale) / self.c_resolution

        # 截断到合法范围 [0, num_buckets - 1]
        bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)

        # 转换为整数索引
        bucket_indices = np.floor(bucket_indices + 0.5).astype(int)

        # remove the sort
        bucket_indices.sort()
        tokens = np.array(['C_'+str(indices) for indices in bucket_indices])
        return tokens

    def process_h_spectrum(self, h_spectrum_values, H_type=None, J_value=None, nH=None):
        # 1. 找到 atoms 中等于 "H" 且 index_dataset 对应位置为 1 的位置
        # atoms_array = np.array(atoms)
        # index_array = np.array(index_data)
        h_spectrum_values = np.array(h_spectrum_values)
        H_type_array = np.array(H_type)
        J_value_array = np.array(J_value)
        nH_array = np.array(nH)
        # # 找到满足条件的位置
        # h_indices = np.where((atoms_array == "H") & (index_array == 1))[0]

        # # 2. 提取这些位置在 spectrum_dataset 中的谱值
        # h_spectrum_values = spectrum[h_indices]

        # 3. 计算桶的数量
        num_buckets = np.ceil(
            (self.h_spectrum_max_scale - self.h_spectrum_min_scale) / self.h_resolution
        ).astype(int)

        # 4. 将谱值映射到桶索引
        # 先标准化到 [0, num_buckets)
        bucket_indices = (h_spectrum_values - self.h_spectrum_min_scale) / self.h_resolution

        # 截断到合法范围 [0, num_buckets - 1]
        bucket_indices = np.clip(bucket_indices, 0, num_buckets - 1)

        # 转换为整数索引
        bucket_indices = np.floor(bucket_indices + 0.5).astype(int)

        # remove the sort
        bucket_indices.sort()
        tokens = np.array(['H_'+str(indices) for indices in bucket_indices])

        def process_nH(nH_values):
            nH_tokens = np.array([str(value)+'H' for value in nH_values])
            return nH_tokens

        def process_Htype(h_type_values):
            h_type_tokens = np.array(['T_' + value.replace(' ', '_') for value in h_type_values])
            return h_type_tokens

        def round_to_half(x):
            return round(round(x * 2) / 2, 1)

        def process_jvalue(J_values):
            J_value_tokens = []
            for value in J_values:
                if value is None:
                    current_token = ['J_None']
                    J_value_tokens.append(current_token)
                else:
                    current_token = [round_to_half(float(item)) for item in value.split('_') if item]
                    current_token = ['J_' + str(item) for item in current_token]
                    J_value_tokens.append(current_token)
            return J_value_tokens


        if self.use_htype:
            h_type_tokens = process_Htype(H_type_array)
        if self.use_nh:
            nH_tokens = process_nH(nH_array)
        if self.use_jvalue:
            j_value_tokens = process_jvalue(J_value_array)

        combined_token = []
        # 8.04 7.99 t 1H J 5.13
        for idx in range(len(tokens)):
            combined_token.append(tokens[idx])
            if self.use_htype:
                combined_token.append(h_type_tokens[idx])
            if self.use_nh:
                combined_token.append(nH_tokens[idx])
            if self.use_jvalue:
                combined_token.extend(j_value_tokens[idx])

        return np.array(combined_token)

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        nmr_sample = self.nmr_dataset[index]
        c_tokens = None
        h_tokens = None
        if self.use_cnmr:
            c_nmr_peaks = nmr_sample['c_nmr_peaks']
            c_shifts = [peak['delta (ppm)'] for peak in c_nmr_peaks]
            c_tokens = self.process_c_spectrum(c_shifts)
        if self.use_hnmr:
            h_nmr_peaks = nmr_sample['h_nmr_peaks']
            h_shifts = [peak['centroid'] for peak in h_nmr_peaks]
            # h_shifts = [(peak['rangeMax'],peak['rangeMin']) for peak in h_nmr_peaks]

            if self.use_htype:
                H_type = [peak['category'] for peak in h_nmr_peaks]
            else:
                H_type = None

            if self.use_jvalue:
                J_value = [peak['j_values'] if peak['j_values'] != '_' else None for peak in h_nmr_peaks]
            else:
                J_value = None

            if self.use_nh:
                nH = [peak['nH'] for peak in h_nmr_peaks]
            else:
                nH = None

            h_tokens = self.process_h_spectrum(h_shifts, H_type, J_value, nH)
        if c_tokens is None:
            return  h_tokens
        if h_tokens is None:
            return  c_tokens
        return np.concatenate((c_tokens, h_tokens))

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)