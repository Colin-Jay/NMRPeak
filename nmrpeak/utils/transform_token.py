import math
from nmrpeak.utils.vocab_rules import NUMERICAL_RULES, CATEGORICAL_RULES
from typing import List, Union
import re
from rdkit.Chem import rdchem
from dataclasses import dataclass


def get_transformed_numerical_token(value: float, token_type: str) -> str:
    
    if token_type not in NUMERICAL_RULES:
        raise ValueError(f"Unknown token type: {token_type}")
    
    rule = NUMERICAL_RULES[token_type]
    value = round(value, rule['precision'])
    
    # 遍历所有区间找到匹配的规则
    for interval in rule['intervals']:
        lower_bound, upper_bound, step, display_precision, template = interval
        
        if lower_bound <= value < upper_bound:
            if step is None:  # 固定区间，直接返回模板
                return template
            
            # 动态计算区间边界（使用整数运算避免精度问题）
            if step < 1:
                # 对于小数步长，使用整数运算
                multiplier = 10 ** rule['precision']
                value_int = round(value * multiplier)
                step_int = round(step * multiplier)
                lower_int = math.floor(value_int / step_int) * step_int
                lower = lower_int / multiplier
            else:
                # 对于整数步长，直接计算
                if step == 1:
                    lower = math.floor(value)
                else:
                    # 相对偏移量计算
                    relative_value = value - lower_bound
                    relative_units = round(relative_value / step, 10)
                    lower_units = math.floor(relative_units)
                    lower = lower_bound + lower_units * step
            
            upper = lower + step
            
            # 格式化输出
            if display_precision == 0:
                return template.format(lower=round(lower, 0), upper=round(upper, 0))
            elif display_precision == 1:
                return template.format(lower=round(lower, 1), upper=round(upper, 1))
            elif display_precision == 2:
                return template.format(lower=round(lower, 2), upper=round(upper, 2))
    

    return f"{token_type}_unk"

def get_original_value_from_token(token: str, token_type: str) -> float:
    if token_type not in NUMERICAL_RULES:
        raise ValueError(f"Unknown token type: {token_type}")
    
    rule = NUMERICAL_RULES[token_type]
    precision = rule['precision']
    
    if "∞" in token:
        if token.startswith(f"{token_type}_-∞"):
            return round(float(token.split("_")[-1]), precision)
        elif token.endswith("_∞"):
            return round(float(token.split("_")[-2]), precision)
    else:
        parts = token.split("_")
        lower = float(parts[-2])
        upper = float(parts[-1])
        if lower == upper:
            return round(lower, precision)
        return round((lower + upper) / 2, precision)

def parse_j_values(j_values_str: str) -> List[float]:
    """Parse J-values string and extract numeric values"""
    if not j_values_str or j_values_str == '_':
        return []
    
    j_values = []
    # Remove underscores and split by common delimiters
    j_str = j_values_str.replace('_', ' ').strip()
    if not j_str:
        return []
        
    # Split by spaces, commas, or other delimiters
    parts = j_str.replace(',', ' ').split()
    
    for part in parts:
        try:
            # Extract numeric value from string
            import re
            numbers = re.findall(r'\d+\.?\d*', part)
            for num_str in numbers:
                j_values.append(float(num_str))
        except ValueError:
            continue
    j_values = sorted(j_values, reverse=True)
    return j_values


def generate_numerical_vocabulary(token_type: str) -> List[str]:

    if token_type not in NUMERICAL_RULES:
        raise ValueError(f"Unknown token type: {token_type}")
    
    rule = NUMERICAL_RULES[token_type]
    vocabulary = []
    
    for interval in rule['intervals']:
        lower_bound, upper_bound, step, display_precision, template = interval
        
        if step is None:  # 固定区间
            vocabulary.append(template)
        else:
            # 生成该区间的所有可能token
            if step < 1:
                # 小数步长，使用整数运算生成
                multiplier = 10 ** rule['precision']
                start = int(lower_bound * multiplier)
                end = int(upper_bound * multiplier)
                step_int = int(step * multiplier)
                
                for value_int in range(start, end, step_int):
                    lower = value_int / multiplier
                    upper = (value_int + step_int) / multiplier
                    
                    if display_precision == 1:
                        token = template.format(lower=round(lower, 1), upper=round(upper, 1))
                    elif display_precision == 2:
                        token = template.format(lower=round(lower, 2), upper=round(upper, 2))
                    else:
                        token = template.format(lower=round(lower, 0), upper=round(upper, 0))
                    
                    vocabulary.append(token)
            else:
                # 整数步长
                if step == 1:
                    # 直接整数范围
                    for lower in range(int(lower_bound), int(upper_bound)):
                        upper = lower + 1
                        token = template.format(lower=lower, upper=upper)
                        vocabulary.append(token)
                else:
                    # 相对偏移量计算
                    num_steps = int((upper_bound - lower_bound) / step)
                    for i in range(num_steps):
                        lower = lower_bound + i * step
                        upper = lower + step
                        if display_precision == 1:
                            token = template.format(lower=round(lower, 1), upper=round(upper, 1))
                        else:
                            token = template.format(lower=round(lower, 0), upper=round(upper, 0))

                        vocabulary.append(token)

    # vocabulary.append(f"{token_type}_unk")
    # vocabulary.append(f"{token_type}_end")

    return vocabulary



def parse_molecular_formula(formula):
    # 把 +/- 也当成一个“符号元素”捕获
    pattern = r'([A-Z][a-z]?|[+-])(\d*)'
    matches = re.findall(pattern, formula)
    result = []
    for symbol, count in matches:
        count = int(count) if count else 1
        result.append(symbol)
        if count > 1:
            result.append(count)
    return result

def parse_molecular_formula_to_dict(formula):
    pattern = r'([A-Z][a-z]?|[+-])(\d*)'
    matches = re.findall(pattern, formula)
    
    formula_dict = {}
    for element, count in matches:
        if element:
            count = int(count) if count else 1
            formula_dict[element] = formula_dict.get(element, 0) + count
    
    return formula_dict

def formula_dict_to_formula_str(ele_count: dict) -> str:
    counts = {}
    charge = 0

    for key, val in ele_count.items():
        if key == "+":
            charge += int(val)
        elif key == "-":
            charge -= int(val)
        else:
            if int(val) > 0:
                counts[key] = int(val)

    # Hill order: C first, H second, then alphabetical
    hill_order = []
    if "C" in counts:
        hill_order.append("C")
        if "H" in counts:
            hill_order.append("H")
    elif "H" in counts:
        hill_order.append("H")

    remaining = sorted(k for k in counts if k not in ("C", "H"))
    hill_order.extend(remaining)

    formula_parts = []
    for elem in hill_order:
        n = counts[elem]
        formula_parts.append(elem if n == 1 else f"{elem}{n}")

    formula = "".join(formula_parts)

    # Charge suffix: +3 / -2 / + / - / ""
    if charge == 0:
        charge_str = ""
    elif charge == 1:
        charge_str = "+"
    elif charge == -1:
        charge_str = "-"
    elif charge > 1:
        charge_str = f"+{charge}"
    else:
        charge_str = f"-{abs(charge)}"

    return formula + charge_str

def get_transformed_formula_token(value: Union[int, str]) -> str:
    pt = rdchem.GetPeriodicTable()
    if isinstance(value, str):
        if value in ['+', '-']:
            return f'formula_charge_{value}'
        else:
            # 验证元素符号是否有效
            try:
                atomic_num = pt.GetAtomicNumber(value)
                if CATEGORICAL_RULES['formula_element']['min'] <= atomic_num <= CATEGORICAL_RULES['formula_element']['max']:
                    return f'formula_ele_{value}'
                else:
                    # 无效元素符号，跳过或处理为未知
                    return f'formula_unk'
            except:
                return f'formula_unk'
    elif isinstance(value, int):
        if CATEGORICAL_RULES['formula_count']['min'] <= value <= CATEGORICAL_RULES['formula_count']['max']:
            return f'formula_cnt_{value}'
        else:
            return f'formula_unk'


def generate_formula_vocabulary() -> List[str]:

    pt = rdchem.GetPeriodicTable()
    vocabulary = []
    
    # 生成元素符号标记
    for z in range(CATEGORICAL_RULES['formula_element']['min'], CATEGORICAL_RULES['formula_element']['max']+1):
        symbol = pt.GetElementSymbol(z)
        vocabulary.append(f'formula_ele_{symbol}')
    
    # 生成元素计数标记 (2-100)
    for count in range(CATEGORICAL_RULES['formula_count']['min'], CATEGORICAL_RULES['formula_count']['max']+1):
        vocabulary.append(f'formula_cnt_{count}')
    
    # 添加电荷标记
    vocabulary.append('formula_charge_+')
    vocabulary.append('formula_charge_-')  
    # vocabulary.append('formula_unk')

    return vocabulary

def generate_hnmr_nh_vocabulary() -> List[str]:
    """1H-NMR 氢数目词表"""
    vocabulary = []
    for nh in range(CATEGORICAL_RULES['hnmr_nH']['min'],
                    CATEGORICAL_RULES['hnmr_nH']['max'] + 1):
        vocabulary.append(f'hnmr_nH_{nh}')
    return vocabulary


def generate_hnmr_category_vocabulary() -> List[str]:
    """1H-NMR 氢类型词表"""
    vocabulary = []
    for category in CATEGORICAL_RULES['hnmr_category']:
        vocabulary.append(f"hnmr_category_{category.replace(' ', '_')}")
    return vocabulary


def generate_condition_vocabulary() -> List[str]:

    cnmr_shift_vocabulary = generate_numerical_vocabulary('cnmr_shift')
    cnmr_vocabulary = cnmr_shift_vocabulary + ['cnmr_end']

    hnmr_shift_vocabulary = generate_numerical_vocabulary('hnmr_shift')
    hnmr_nh_vocabulary = generate_hnmr_nh_vocabulary()
    hnmr_category_vocabulary = generate_hnmr_category_vocabulary()
    hnmr_jvalue_vocabulary = generate_numerical_vocabulary('hnmr_jvalue')
    hnmr_vocabulary = hnmr_shift_vocabulary + hnmr_nh_vocabulary + hnmr_category_vocabulary + hnmr_jvalue_vocabulary + ['hnmr_end']

    formula_vocabulary = generate_formula_vocabulary()

    total_vocabulary = ["[CLS]", "[PAD]", "[SEP]", "[UNK]"] + cnmr_vocabulary + hnmr_vocabulary + formula_vocabulary

    return total_vocabulary

def get_original_category_from_token(token: str) -> str:
    """Extract the original value from a categorical token as a string."""
    return token[token.rfind('_') + 1:]


# def parse_generated_hnmr_peaks(data_list):

#     filtered = [item for item in data_list if item.startswith('hnmr_')]
    
#     peaks = []
#     i = 0
    
#     while i < len(filtered):
#         peak = {}
#         # 1. 解析第一个shift（峰的最大值）
#         if i < len(filtered) and filtered[i].startswith('hnmr_shift_'):
#             peak['rangeMax'] = get_original_value_from_token(filtered[i], 'hnmr_shift')
#             i += 1
#         else:
#             break
        
#         # 2. 解析第二个shift（峰的最小值）
#         if i < len(filtered) and filtered[i].startswith('hnmr_shift_'):
#             peak['rangeMin'] = get_original_value_from_token(filtered[i], 'hnmr_shift')
#             i += 1
#         else:
#             break
        
#         # 3. 解析category（峰的类型）
#         if i < len(filtered) and filtered[i].startswith('hnmr_category_'):
#             peak['category'] = get_original_category_from_token(filtered[i])
#             i += 1
#         else:
#             break
        
#         # 4. 解析nH（积分）
#         if i < len(filtered) and filtered[i].startswith('hnmr_nH_'):
#             peak['nH'] = int(get_original_category_from_token(filtered[i]))
#             i += 1
#         else:
#             break
        
#         # 5. 解析j（耦合常数，可选，支持多个值）
#         j_values = []
#         while i < len(filtered) and filtered[i].startswith('hnmr_j_'):
#             j_values.append(get_original_value_from_token(filtered[i], 'hnmr_jvalue'))
#             i += 1
#         peak['j_values'] = '_'.join(map(str, j_values)) if j_values else ''
#         peak['j_values'] += '_'
        
#         # 验证峰是否有必需的字段
#         if all(key in peak for key in ['rangeMax', 'rangeMin', 'category', 'nH']):
#             peaks.append(peak)
    
#     return peaks

def parse_generated_hnmr_peaks(data_list):
    filtered = [item for item in data_list if item.startswith('hnmr_')]
    
    peaks = []
    i = 0
    
    while i < len(filtered):
        peak = {}
        start_index = i
        
        # 1. 解析第一个shift（峰的最大值）
        if i < len(filtered) and filtered[i].startswith('hnmr_shift_'):
            peak['rangeMax'] = get_original_value_from_token(filtered[i], 'hnmr_shift')
            i += 1
        else:
            # 跳过当前token，寻找下一个可能的峰起始点
            i += 1
            continue
        
        # 2. 解析第二个shift（峰的最小值）
        if i < len(filtered) and filtered[i].startswith('hnmr_shift_'):
            peak['rangeMin'] = get_original_value_from_token(filtered[i], 'hnmr_shift')
            i += 1
        else:
            # 回到起始位置+1，重新开始寻找
            i = start_index + 1
            continue
        
        # 3. 解析category（峰的类型）
        if i < len(filtered) and filtered[i].startswith('hnmr_category_'):
            peak['category'] = get_original_category_from_token(filtered[i])
            i += 1
        else:
            i = start_index + 1
            continue
        
        # 4. 解析nH（积分）
        if i < len(filtered) and filtered[i].startswith('hnmr_nH_'):
            peak['nH'] = int(get_original_category_from_token(filtered[i]))
            i += 1
        else:
            i = start_index + 1
            continue
        
        # 5. 解析j（耦合常数，可选，支持多个值）
        j_values = []
        while i < len(filtered) and filtered[i].startswith('hnmr_j_'):
            j_values.append(get_original_value_from_token(filtered[i], 'hnmr_jvalue'))
            i += 1
        peak['j_values'] = '_'.join(map(str, j_values)) if j_values else ''
        peak['j_values'] += '_'
        
        # 验证峰是否有必需的字段
        if all(key in peak for key in ['rangeMax', 'rangeMin', 'category', 'nH']):
            peaks.append(peak)
        else:
            # 理论上不会到这里，因为前面已经检查过了
            i = start_index + 1
    
    return peaks

def parse_generated_cnmr_peaks(data_list):
    """
    Parse generated C-NMR peaks from a list of tokens.
    Extracts 'cnmr_shift_' tokens and converts them into peaks with 'delta (ppm)'.
    """
    filtered = [item for item in data_list if item.startswith('cnmr_shift_')]
    
    peaks = []
    for token in filtered:
        peak = {}
        # Extract the original value from the token
        peak['delta (ppm)'] = get_original_value_from_token(token, 'cnmr_shift')
        peaks.append(peak)
    
    return peaks


# @dataclass
# class HNMRPeak:
#     """1H NMR峰数据结构"""
#     shift_min: float
#     shift_max: float
#     multiplicity: str
#     integration: str
#     coupling_constants: List[float]
    
#     @property
#     def shift_center(self) -> float:
#         """计算化学位移中心值"""
#         return (self.shift_min + self.shift_max) / 2
    
#     @property
#     def shift_range(self) -> float:
#         """计算化学位移范围"""
#         return abs(self.shift_max - self.shift_min)

from nmrpeak.utils.spectrum_similarity_scorer import HNMRPeak

def dict_to_hnmr_peak(peak_dict: dict) -> HNMRPeak:
    return HNMRPeak(
        shift_min=float(peak_dict['rangeMin']),
        shift_max=float(peak_dict['rangeMax']),
        multiplicity=peak_dict['category'],
        integration=str(peak_dict['nH']),
        coupling_constants=parse_j_values(peak_dict.get('j_values', '_'))
    )


def convert_peaks_list(peaks_list: List[dict]) -> List[HNMRPeak]:
    return [dict_to_hnmr_peak(peak) for peak in peaks_list]



if __name__ == '__main__':
    cnmr_shift_vocabulary = generate_numerical_vocabulary('cnmr_shift')
    hnmr_shift_vocabulary = generate_numerical_vocabulary('hnmr_shift')
    formula_vocabulary = generate_hnmr_nh_vocabulary()
    formula_vocabulary = generate_hnmr_category_vocabulary()
    hnmr_jvalue_vocabulary = generate_numerical_vocabulary('hnmr_jvalue')

