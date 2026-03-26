
from functools import lru_cache
from typing import List, Dict, Any, Tuple 
from rdkit.Chem import rdchem
from nmrpeak.utils.transform_token import get_transformed_numerical_token, get_transformed_formula_token, parse_molecular_formula, parse_j_values
from nmrpeak.utils.vocab_rules import CATEGORICAL_RULES
from unicore.data import BaseWrapperDataset
import numpy as np
import random
import copy

class NMRTokenizeDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset,
        use_cnmr: bool = True,
        use_hnmr: bool = True,
        use_h_nh: bool = True,
        use_h_jvalue: bool = True,
        use_h_category: bool = True,
        use_range_shift: bool = False,  # True: use rangeMax/Min, False: use centroid
        use_formula: bool = True,
        # Data augmentation parameters
        use_augmentation: bool = False,
        aug_peak_duplicate: bool = False,
        aug_peak_remove: bool = False,
        aug_single_shift: bool = False,
        aug_global_shift: bool = False,
        aug_hnmr_nh: bool = False,
        aug_hnmr_category: bool = False,
        aug_token_mask: bool = False,
        aug_prob: float = 0.3,
        aug_mask_prob: float = 0.15,
    ):
        super(NMRTokenizeDataset, self).__init__(dataset)
        self.dataset = dataset
        self.use_cnmr = use_cnmr
        self.use_hnmr = use_hnmr
        self.use_h_nh = use_h_nh
        self.use_h_jvalue = use_h_jvalue
        self.use_h_category = use_h_category
        self.use_range_shift = use_range_shift
        self.use_formula = use_formula
        
        # Data augmentation settings
        self.use_augmentation = use_augmentation
        self.aug_peak_duplicate = aug_peak_duplicate
        self.aug_peak_remove = aug_peak_remove
        self.aug_single_shift = aug_single_shift
        self.aug_global_shift = aug_global_shift
        self.aug_hnmr_nh = aug_hnmr_nh
        self.aug_hnmr_category = aug_hnmr_category
        self.aug_token_mask = aug_token_mask
        self.aug_prob = aug_prob
        self.aug_mask_prob = aug_mask_prob
        
        # H-NMR predefined categories
        self.h_categorys = CATEGORICAL_RULES['hnmr_category']
        self.h_nh_values = list(range(CATEGORICAL_RULES['hnmr_nH']['min'], CATEGORICAL_RULES['hnmr_nH']['max']+1))  
        
        self.pt = rdchem.GetPeriodicTable()
            
    def get_cnmr_shift_token(self, shift: float) -> str:
        """Convert C-NMR shift to token"""
        return get_transformed_numerical_token(shift, 'cnmr_shift')

    def get_hnmr_shift_token(self, shift: float) -> str:
        """Convert H-NMR shift to token"""
        return get_transformed_numerical_token(shift, 'hnmr_shift')

    def get_jvalue_token(self, j_value: float) -> str:
        """Convert J-value to token"""
        return get_transformed_numerical_token(j_value, 'hnmr_jvalue')

    def tokenize_formula(self, formula: str) -> List[str]:
        if not formula:
            return []
            
        tokens = []
        parsed_formula = parse_molecular_formula(formula)
        
        for item in parsed_formula:
            transformed_formula_token = get_transformed_formula_token(item)
            tokens.append(transformed_formula_token)
        
        return tokens
    
    def sort_cnmr_peaks(self, peaks: List[Dict]) -> List[Dict]:
        """Sort C-NMR peaks by delta (ppm) value"""
        if not peaks:
            return peaks
        return sorted(peaks, key=lambda x: x.get('delta (ppm)', 0), reverse=True)
    
    def sort_hnmr_peaks(self, peaks: List[Dict]) -> List[Dict]:
        """Sort H-NMR peaks by shift value (centroid or delta)"""
        if not peaks:
            return peaks
        
        def get_shift_value(peak):
            if 'centroid' in peak:
                return peak['centroid']
            elif 'rangeMax' in peak and 'rangeMin' in peak:
                return (peak['rangeMax'] + peak['rangeMin']) / 2
            return 0
        
        return sorted(peaks, key=get_shift_value, reverse=True)
    
    def apply_shift_augmentation(self, peaks: List[Dict], is_cnmr: bool, global_shift: bool = False) -> List[Dict]:
        """Apply shift augmentation to peaks"""
        if not peaks:
            return peaks
            
        augmented_peaks = copy.deepcopy(peaks)
        
        if global_shift:
            # Global shift: C-NMR ±0.5, H-NMR ±0.15
            shift_range = 0.5 if is_cnmr else 0.25
            shift_offset = random.uniform(shift_range/5, shift_range)
            if random.random() > 0.5:
                shift_offset = -shift_offset
            for peak in augmented_peaks:
                self._apply_shift_to_peak(peak, shift_offset, is_cnmr)
        else:
            # Single peak shift: C-NMR ±1.0, H-NMR ±0.3
            shift_range = 1.0 if is_cnmr else 0.3
            if augmented_peaks:
                peak_idx = random.randint(0, len(augmented_peaks) - 1)
                shift_offset = random.uniform(shift_range/2, shift_range)
                if random.random() > 0.5:
                    shift_offset = -shift_offset
                self._apply_shift_to_peak(augmented_peaks[peak_idx], shift_offset, is_cnmr)

        
        # Re-sort peaks after shifting to maintain order
        if is_cnmr:
            augmented_peaks = self.sort_cnmr_peaks(augmented_peaks)
        else:
            augmented_peaks = self.sort_hnmr_peaks(augmented_peaks)
        
        return augmented_peaks
    
    def _apply_shift_to_peak(self, peak: Dict, shift_offset: float, is_cnmr: bool):
        """Apply shift offset to a single peak"""
        if is_cnmr:
            if 'delta (ppm)' in peak:
                peak['delta (ppm)'] += shift_offset
        else:
            # H-NMR
            if 'centroid' in peak:
                peak['centroid'] += shift_offset
            if 'rangeMax' in peak:
                peak['rangeMax'] += shift_offset
            if 'rangeMin' in peak:
                peak['rangeMin'] += shift_offset
    
    def apply_peak_augmentation(self, peaks: List[Dict], is_cnmr: bool, duplicate: bool = True) -> List[Dict]:
        """Apply peak duplication or removal augmentation"""
        if not peaks:
            return peaks
            
        augmented_peaks = copy.deepcopy(peaks)
        
        if duplicate and len(augmented_peaks) > 0:
            # Duplicate a random peak
            peak_idx = random.randint(0, len(augmented_peaks) - 1)
            duplicated_peak = copy.deepcopy(augmented_peaks[peak_idx])

            shift_range = 1.0 if is_cnmr else 0.3
            shift_offset = random.uniform(-shift_range, shift_range)
            self._apply_shift_to_peak(duplicated_peak, shift_offset, is_cnmr=is_cnmr)

            augmented_peaks.append(duplicated_peak)
            
            # Re-sort to maintain order
            if is_cnmr:
                augmented_peaks = self.sort_cnmr_peaks(augmented_peaks)
            else:
                augmented_peaks = self.sort_hnmr_peaks(augmented_peaks)
                
        elif not duplicate and len(augmented_peaks) > 5:
            # Remove a random peak (only if more than 5 peak exists)
            peak_idx = random.randint(0, len(augmented_peaks) - 1)
            augmented_peaks.pop(peak_idx)
            # No need to re-sort after removal
        
        return augmented_peaks

    def apply_attribute_augmentation(self, peaks: List[Dict],  attribute: str, attribute_list: List) -> List[Dict]:
        """Apply random replacement of attributes for NMR peaks (nH and category...)"""
        if not peaks:
            return peaks
            
        augmented_peaks = copy.deepcopy(peaks)
        peak_idx = random.randint(0, len(augmented_peaks) - 1)
        
        if attribute in augmented_peaks[peak_idx]:
            # Choose a random nH value from valid range
            new_attr = random.choice(attribute_list)
            augmented_peaks[peak_idx][attribute] = new_attr
        
        return augmented_peaks

    def apply_token_masking(self, tokens: List[str]) -> List[str]:
        """Apply token masking augmentation"""
        if not tokens:
            return tokens
            
        augmented_tokens = tokens.copy()
        
        for i in range(len(augmented_tokens)):
            if random.random() < self.aug_mask_prob:
                # Don't mask end tokens and formula tokens
                if not augmented_tokens[i].endswith('_end') and not augmented_tokens[i].startswith('formula_'):
                    augmented_tokens[i] = '[MASK]'
        
        return augmented_tokens
    
    def augment_item(self, item: Dict) -> Dict:
        """Apply data augmentation to an item before tokenization"""
        augmented_item = copy.deepcopy(item)
        
        # Apply augmentations to C-NMR peaks
        if 'c_nmr_peaks' in augmented_item and augmented_item['c_nmr_peaks']:
            c_peaks = augmented_item['c_nmr_peaks']
            # 1. Peak duplication
            if self.aug_peak_duplicate and random.random() < self.aug_prob:
                c_peaks = self.apply_peak_augmentation(c_peaks, is_cnmr=True, duplicate=True)
            
            # 2. Peak removal
            if self.aug_peak_remove and random.random() < self.aug_prob:
                c_peaks = self.apply_peak_augmentation(c_peaks, is_cnmr=True, duplicate=False)
            
            # 3. Single peak shift
            if self.aug_single_shift and random.random() < self.aug_prob:
                c_peaks = self.apply_shift_augmentation(c_peaks, is_cnmr=True, global_shift=False)
            
            # 4. Global shift
            if self.aug_global_shift:
                c_peaks = self.apply_shift_augmentation(c_peaks, is_cnmr=True, global_shift=True)
            
            augmented_item['c_nmr_peaks'] = c_peaks
        
        # Apply augmentations to H-NMR peaks
        if 'h_nmr_peaks' in augmented_item and augmented_item['h_nmr_peaks']:
            h_peaks = augmented_item['h_nmr_peaks']
            
            # 1. Peak duplication
            if self.aug_peak_duplicate and random.random() < self.aug_prob:
                h_peaks = self.apply_peak_augmentation(h_peaks, is_cnmr=False, duplicate=True)
            
            # 2. Peak removal
            if self.aug_peak_remove and random.random() < self.aug_prob:
                h_peaks = self.apply_peak_augmentation(h_peaks, is_cnmr=False, duplicate=False)
            
            # 3. Single peak shift
            if self.aug_single_shift and random.random() < self.aug_prob:
                h_peaks = self.apply_shift_augmentation(h_peaks, is_cnmr=False, global_shift=False)
            
            # 4. Global shift
            if self.aug_global_shift:
                h_peaks = self.apply_shift_augmentation(h_peaks, is_cnmr=False, global_shift=True)
                # print("aug_global_shift", h_peaks)
            
            # 5. H-NMR nH replacement 
            if self.aug_hnmr_nh and random.random() < self.aug_prob:
                h_peaks = self.apply_attribute_augmentation(h_peaks, attribute='nH', attribute_list=self.h_nh_values)
                # print("aug_hnmr_nh", h_peaks)
                
            # 6. H-NMR category replacement
            if self.aug_hnmr_category and random.random() < self.aug_prob:
                h_peaks = self.apply_attribute_augmentation(h_peaks, attribute='category', attribute_list=self.h_categorys)
                # print("aug_hnmr_category", h_peaks)
            

            augmented_item['h_nmr_peaks'] = h_peaks
        
        return augmented_item
    
    def tokenize_cnmr_peaks(self, c_nmr_peaks: List[Dict], include_end_token: bool = True) -> List[str]:
        """Tokenize C-NMR peaks"""
        if not c_nmr_peaks:
            return []
        
        # Ensure peaks are sorted by delta (ppm)
        sorted_peaks = self.sort_cnmr_peaks(c_nmr_peaks)
        
        tokens = []
        for peak in sorted_peaks:
            shift = peak['delta (ppm)']
            shift_token = self.get_cnmr_shift_token(shift)
            tokens.append(shift_token)

        if include_end_token:
            tokens.append("cnmr_end")
        
        return tokens
    
    def tokenize_hnmr_peaks(self, h_nmr_peaks: List[Dict], include_end_token: bool = True) -> List[str]:
        """Tokenize H-NMR peaks"""
        if not h_nmr_peaks:
            return []
        
        # Ensure peaks are sorted by shift value
        sorted_peaks = self.sort_hnmr_peaks(h_nmr_peaks)
        
        tokens = []
        for peak in sorted_peaks:
            peak_tokens = []
            
            # Handle shift tokens
            if self.use_range_shift:
                # Use range (rangeMax and rangeMin)
                if 'rangeMax' in peak and 'rangeMin' in peak:
                    max_token = self.get_hnmr_shift_token(peak['rangeMax'])
                    min_token = self.get_hnmr_shift_token(peak['rangeMin'])
                    peak_tokens.extend([max_token, min_token])
                elif 'centroid' in peak :
                    # Fallback to centroid if range not available
                    centroid_token = self.get_hnmr_shift_token(peak['centroid'])
                    peak_tokens.append(centroid_token)
                    peak_tokens.append(centroid_token)
                elif 'delta' in peak:
                    # Fallback to delta if centroid not available
                    delta_token = self.get_hnmr_shift_token(peak['delta'])
                    peak_tokens.append(delta_token)
                    peak_tokens.append(delta_token)
                else:
                    raise ValueError("Both 'rangeMax' and 'rangeMin' must be present in the peak dictionary.")
            else:
                # Use centroid
                if 'centroid' in peak:
                    centroid_token = self.get_hnmr_shift_token(peak['centroid'])
                    peak_tokens.append(centroid_token)
                elif 'delta' in peak:
                    delta_token = self.get_hnmr_shift_token(peak['delta'])
                    peak_tokens.append(delta_token)
                else:
                    if 'rangeMax' in peak and 'rangeMin' in peak:
                        # Fallback to average of range if centroid not available
                        avg_shift = (peak['rangeMax'] + peak['rangeMin']) / 2
                        avg_token = self.get_hnmr_shift_token(avg_shift)
                        peak_tokens.append(avg_token)
                    else:
                        raise ValueError("'centroid' must be present in the peak dictionary when not using range shift.")
                        
            # Handle type tokens
            if self.use_h_category:
                if 'category' in peak:
                    category = peak['category'].replace(' ', '_')
                    if category in self.h_categorys:
                        peak_tokens.append(f"hnmr_category_{category}")
                    else:
                        peak_tokens.append("hnmr_unk")
                else:
                    raise ValueError("'category' must be present in the peak dictionary.")
            
            # Handle nH tokens
            if self.use_h_nh:
                if 'nH' in peak:
                    nh = peak['nH']
                    if nh in self.h_nh_values:
                        peak_tokens.append(f"hnmr_nH_{nh}")
                    else:
                        peak_tokens.append("hnmr_unk")
                else:
                    raise ValueError("'nH' must be present in the peak dictionary.")
            
            # Handle J-value tokens
            if self.use_h_jvalue:
                if 'j_values' in peak:
                    j_values = parse_j_values(peak['j_values'])
                    for j_val in j_values:
                        j_token = self.get_jvalue_token(j_val)
                        peak_tokens.append(j_token)
                else:
                    raise ValueError("'j_values' must be present in the peak dictionary.")
            
            tokens.extend(peak_tokens)
        
        if include_end_token:
            tokens.append("hnmr_end")
        
        return tokens
    
    def tokenize_item(self, item: Dict, include_end_tokens: bool = True, include_formula: bool = True) -> List[str]:
        """Tokenize a single dataset item with flexible options"""
        tokenized_item = []
        
        if self.use_cnmr and 'c_nmr_peaks' in item and item['c_nmr_peaks']:
            cnmr_tokens = self.tokenize_cnmr_peaks(item['c_nmr_peaks'], include_end_token=include_end_tokens)
            tokenized_item += cnmr_tokens
        
        if self.use_hnmr and 'h_nmr_peaks' in item and item['h_nmr_peaks']:
            hnmr_tokens = self.tokenize_hnmr_peaks(item['h_nmr_peaks'], include_end_token=include_end_tokens)
            tokenized_item += hnmr_tokens
        
        if include_formula and self.use_formula and 'molecular_formula' in item and item['molecular_formula']:
            formula_tokens = self.tokenize_formula(item['molecular_formula'])
            tokenized_item += formula_tokens
        
        if not tokenized_item:
            return ['[UNK]']

        return tokenized_item
    
    def __len__(self):
        return len(self.dataset)
    
    @lru_cache(maxsize=16)
    def __getitem__(self, idx) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns 4 versions of tokenized data:
        1. Original with end tokens and formula
        2. Original without end tokens and formula  
        3. Augmented version (default to original if augmentation disabled)
        4. Masked version (applied on augmented version)
        """
        item = self.dataset[idx]
        
        # 1. Original tokens with end tokens and formula
        original_full = self.tokenize_item(item, include_end_tokens=True, include_formula=True)
        
        # 2. Original tokens without end tokens and formula
        original_minimal = self.tokenize_item(item, include_end_tokens=False, include_formula=False)
        
        # 3. Augmented version (or original if augmentation disabled)
        if self.use_augmentation:
            augmented_item = self.augment_item(item)
            augmented_tokens = self.tokenize_item(augmented_item, include_end_tokens=True, include_formula=True)
        else:
            augmented_tokens = original_full.copy()
        
        # 4. Masked version (based on augmented version)
        if self.aug_token_mask and self.use_augmentation:
            masked_tokens = self.apply_token_masking(augmented_tokens.copy())
        else:
            masked_tokens = augmented_tokens.copy()
        
        return {
            "original_spec_token": np.array(original_full),
            "original_spec_token_decoder": np.array(original_minimal),
            "augmented_spec_tokens": np.array(augmented_tokens),
            "masked_spec_tokens": np.array(masked_tokens),
        }

class TokenizedNmrDataset(BaseWrapperDataset):
    def __init__(
        self,
        dataset,
        use_cnmr: bool = True,
        use_hnmr: bool = True,
        use_h_nh: bool = True,
        use_h_jvalue: bool = True,
        use_h_category: bool = True,
        use_range_shift: bool = False,  # True: use rangeMax/Min, False: use centroid
        use_formula: bool = True,
        use_spec_end_token: bool = True,
    ):
        super(TokenizedNmrDataset, self).__init__(dataset)
        self.dataset = dataset
        self.use_cnmr = use_cnmr
        self.use_hnmr = use_hnmr
        self.use_h_nh = use_h_nh
        self.use_h_jvalue = use_h_jvalue
        self.use_h_category = use_h_category
        self.use_range_shift = use_range_shift
        self.use_formula = use_formula
        self.use_spec_end_token = use_spec_end_token
        
        # H-NMR predefined categories
        self.h_categorys = CATEGORICAL_RULES['hnmr_category']
        self.h_nh_values = list(range(CATEGORICAL_RULES['hnmr_nH']['min'], CATEGORICAL_RULES['hnmr_nH']['max']+1))  
        
        self.pt = rdchem.GetPeriodicTable()
            
    def get_cnmr_shift_token(self, shift: float) -> str:
        """Convert C-NMR shift to token"""
        return get_transformed_numerical_token(shift, 'cnmr_shift')

    def get_hnmr_shift_token(self, shift: float) -> str:
        """Convert H-NMR shift to token"""
        return get_transformed_numerical_token(shift, 'hnmr_shift')

    def get_jvalue_token(self, j_value: float) -> str:
        """Convert J-value to token"""
        return get_transformed_numerical_token(j_value, 'hnmr_jvalue')

    
    def tokenize_formula(self, formula: str) -> List[str]:
        if not formula:
            return []
            
        tokens = []
        parsed_formula = parse_molecular_formula(formula)
        
        for item in parsed_formula:
            transformed_formula_token = get_transformed_formula_token(item)
            tokens.append(transformed_formula_token)
        
        return tokens
    
    def sort_cnmr_peaks(self, peaks: List[Dict]) -> List[Dict]:
        """Sort C-NMR peaks by delta (ppm) value"""
        if not peaks:
            return peaks
        return sorted(peaks, key=lambda x: x.get('delta (ppm)', 0), reverse=True)
    
    def sort_hnmr_peaks(self, peaks: List[Dict]) -> List[Dict]:
        """Sort H-NMR peaks by shift value (centroid or delta)"""
        if not peaks:
            return peaks
        
        def get_shift_value(peak):
            if 'centroid' in peak:
                return peak['centroid']
            elif 'rangeMax' in peak and 'rangeMin' in peak:
                return (peak['rangeMax'] + peak['rangeMin']) / 2
            return 0
        
        return sorted(peaks, key=get_shift_value, reverse=True)
    
    def tokenize_cnmr_peaks(self, c_nmr_peaks: List[Dict]) -> List[str]:
        """Tokenize C-NMR peaks"""
        if not c_nmr_peaks:
            return []
        
        # Ensure peaks are sorted by delta (ppm)
        sorted_peaks = self.sort_cnmr_peaks(c_nmr_peaks)
        
        tokens = []
        for peak in sorted_peaks:
            shift = peak['delta (ppm)']
            shift_token = self.get_cnmr_shift_token(shift)
            tokens.append(shift_token)

        if self.use_spec_end_token:
            tokens.append("cnmr_end")
        
        return tokens
    
    def tokenize_hnmr_peaks(self, h_nmr_peaks: List[Dict]) -> List[str]:
        """Tokenize H-NMR peaks"""
        if not h_nmr_peaks:
            return []
            
        sorted_peaks = self.sort_hnmr_peaks(h_nmr_peaks)
        
        tokens = []
        for peak in sorted_peaks:
            peak_tokens = []
            
            # Handle shift tokens
            if self.use_range_shift:
                # Use range (rangeMax and rangeMin)
                if 'rangeMax' in peak and 'rangeMin' in peak:
                    max_token = self.get_hnmr_shift_token(peak['rangeMax'])
                    min_token = self.get_hnmr_shift_token(peak['rangeMin'])
                    peak_tokens.extend([max_token, min_token])
                elif 'centroid' in peak :
                    # Fallback to centroid if range not available
                    centroid_token = self.get_hnmr_shift_token(peak['centroid'])
                    peak_tokens.append(centroid_token)
                    peak_tokens.append(centroid_token)
                elif 'delta' in peak:
                    # Fallback to delta if centroid not available
                    delta_token = self.get_hnmr_shift_token(peak['delta'])
                    peak_tokens.append(delta_token)
                    peak_tokens.append(delta_token)
            else:
                # Use centroid
                if 'centroid' in peak:
                    centroid_token = self.get_hnmr_shift_token(peak['centroid'])
                    peak_tokens.append(centroid_token)
                elif 'delta' in peak:
                    # Fallback to delta if centroid not available
                    delta_token = self.get_hnmr_shift_token(peak['delta'])
                    peak_tokens.append(delta_token)
                elif 'rangeMax' in peak and 'rangeMin' in peak:
                    avg_shift = (peak['rangeMax'] + peak['rangeMin']) / 2
                    avg_token = self.get_hnmr_shift_token(avg_shift)
                    peak_tokens.append(avg_token)
            
            # Handle type tokens
            if self.use_h_category and 'category' in peak:
                category = peak['category'].replace(' ', '_')
                if category in self.h_categorys:
                    peak_tokens.append(f"hnmr_category_{category}")
                else:
                    peak_tokens.append("hnmr_unk")
            
            
            # Handle nH tokens
            if self.use_h_nh and 'nH' in peak:
                nh = peak['nH']
                if nh in self.h_nh_values:
                    peak_tokens.append(f"hnmr_nH_{nh}")
                else:
                    peak_tokens.append("hnmr_unk")
               
            # Handle J-value tokens
            if self.use_h_jvalue and 'j_values' in peak:
                j_values = parse_j_values(peak['j_values'])
                for j_val in j_values:
                    j_token = self.get_jvalue_token(j_val)
                    peak_tokens.append(j_token)
            
            tokens.extend(peak_tokens)
        if self.use_spec_end_token:
            tokens.append("hnmr_end")
        return tokens
    
    def tokenize_item(self, item: Dict) -> Dict[str, Any]:
        """Tokenize a single dataset item"""
        tokenized_item = []
        
        if self.use_cnmr and 'c_nmr_peaks' in item and item['c_nmr_peaks']:
            cnmr_tokens = self.tokenize_cnmr_peaks(item['c_nmr_peaks'])
            # tokenized_item['cnmr_tokens'] = cnmr_tokens
            tokenized_item += cnmr_tokens
        
        if self.use_hnmr and 'h_nmr_peaks' in item and item['h_nmr_peaks']:
            hnmr_tokens = self.tokenize_hnmr_peaks(item['h_nmr_peaks'])
            # tokenized_item['hnmr_tokens'] = hnmr_tokens
            tokenized_item += hnmr_tokens
        
        if self.use_formula and 'molecular_formula' in item and item['molecular_formula']:
            formula_tokens = self.tokenize_formula(item['molecular_formula'])
            # tokenized_item['formula_tokens'] = formula_tokens
            tokenized_item += formula_tokens
        
        return np.array(tokenized_item)
    
    def __len__(self):
        return len(self.dataset)
    
    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        return self.tokenize_item(item)