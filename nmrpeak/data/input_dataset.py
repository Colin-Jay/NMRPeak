from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    LMDBDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    SortDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawLabelDataset,
    RawArrayDataset,
    FromNumpyDataset,
)
from nmrpeak.data import (
    KeyDataset,
    # BpeTokenDataset,
    RandomSmilesDataset,
    ConformerSampleDataset,
    DistanceDataset,
    EdgeTypeDataset,
    RemoveHydrogenDataset,
    AtomTypeDataset,
    NormalizeDataset,
    CroppingDataset,
    RightPadDatasetCoord,
    data_utils,
    NmrDataset,
    ParseFormulaDataset,
    NmrTypeDataset,
    NormNmrDataset, 
    TokenizedNmrDataset,
    NormNmrTypeDataset,
    NMRTokenizeDataset,
    FormulaDataset,
    SmilesTokenDataset,
)

def get_molecules_conf_dataset(mol_dataset, args, mol_encoder_dictionary):
    # Prepend and append tokens function
    def PrependAndAppend(dataset, pre_token, app_token):
        dataset = PrependTokenDataset(dataset, pre_token)
        return AppendTokenDataset(dataset, app_token)

    # Processing pipeline
    dataset = mol_dataset

    dataset = CroppingDataset(dataset, args.seed, "atoms", "coordinates", args.max_atoms)
    dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
    
    src_dataset = KeyDataset(dataset, "atoms")
    src_dataset = TokenizeDataset(src_dataset, mol_encoder_dictionary, max_seq_len=args.max_seq_len)
    
    coord_dataset = KeyDataset(dataset, "coordinates")
    
    # Prepend and append BOS and EOS tokens
    src_dataset = PrependAndAppend(src_dataset, mol_encoder_dictionary.bos(), mol_encoder_dictionary.eos())
    
    # Edge type dataset
    edge_type = EdgeTypeDataset(src_dataset, len(mol_encoder_dictionary))
    
    # Process coordinates dataset
    coord_dataset = FromNumpyDataset(coord_dataset)
    coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
    
    # Distance dataset
    distance_dataset = DistanceDataset(coord_dataset)
    
    # Nested dataset
    nest_dataset = NestedDictionaryDataset({
        "mol_conf": {
            "src_tokens": RightPadDataset(
                src_dataset,
                pad_idx=mol_encoder_dictionary.pad(),
            ),
            "src_coord": RightPadDatasetCoord(
                coord_dataset,
                pad_idx=mol_encoder_dictionary.pad(),
            ),
            "src_distance": RightPadDataset2D(
                distance_dataset,
                pad_idx=mol_encoder_dictionary.pad(),
            ),
            "src_edge_type": RightPadDataset2D(
                edge_type,
                pad_idx=mol_encoder_dictionary.pad(),
            ),
        },
    })
    
    return nest_dataset

def get_spec_dataset(spec_dataset, args, spec_encoder_dictionary):

    # Prepend and append tokens function
    def PrependAndAppend(dataset, pre_token, app_token):
        dataset = PrependTokenDataset(dataset, pre_token)
        return AppendTokenDataset(dataset, app_token)

    spec_dataset = NMRTokenizeDataset(
        spec_dataset,
        use_cnmr=args.use_cnmr,
        use_hnmr=args.use_hnmr,
        use_h_nh=args.use_h_nh,
        use_h_jvalue=args.use_h_jvalue,
        use_h_category=args.use_h_category,
        use_range_shift=args.use_range_shift,
        use_formula=False,
        use_augmentation=True, 
        aug_peak_duplicate=True, 
        aug_peak_remove=True, 
        aug_single_shift=True, 
        aug_global_shift=True, 
        aug_hnmr_nh=True, 
        aug_hnmr_category=True, 
        aug_token_mask=True,
        aug_prob=1.0
    )

    original_spec_token_dataset = KeyDataset(spec_dataset, 'original_spec_token')

    original_spec_token_dataset = TokenizeDataset(
            original_spec_token_dataset,
            spec_encoder_dictionary,
            max_seq_len=args.max_seq_len
    )

    original_spec_token_dataset = PrependAndAppend(
        original_spec_token_dataset, spec_encoder_dictionary.bos(), spec_encoder_dictionary.eos()
    )

    nest_dataset = NestedDictionaryDataset(
        {
            "spec": {
                "src_tokens": RightPadDataset(
                    original_spec_token_dataset,
                    pad_idx=spec_encoder_dictionary.pad(),
                ),
            },
        },    
    )
    return nest_dataset