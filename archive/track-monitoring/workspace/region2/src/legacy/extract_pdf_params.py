"""Extract reproduction parameters from 2405.09560.pdf → JSON."""
import json, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

params = {
    'dataset_name_url': {
        'name': 'DR-Train',
        'description': 'Dynamic responses, GPS positions and environmental conditions of two light rail vehicles in Pittsburgh',
        'citation': 'Liu et al. (2019) Scientific Data, 6(1):1-11, DOI:10.1038/s41597-019-0148-9',
        'download_url': None,
        'sub_files_used': None,
        'vehicles': ['LRV 4306', 'LRV 4313'],
        'sensors_LRV4306': ['2x VibraMetrics 5102 (uni-axial, cabin)', '1x PCB 354C03 (tri-axial, central wheel truck)'],
        'sensors_LRV4313': ['2x VibraMetrics 5102 (uni-axial)', '2x PCB 354C03 (tri-axial)'],
        'gps': 'BU 353 GPS antenna'
    },

    'sampling_rate': {
        'acceleration_hz': 1600,
        'gps_hz': 1,
        'note': 'Paper states 1.6 kHz. YOUR local .mat files are 6400 Hz — possible discrepancy in sensor/config/version. Verify before reproducing.'
    },

    'resample_target_fs': None,
    'resample_note': 'No temporal resampling. Spatial alignment used instead: GPS → ICP alignment, then spatial interpolation to remove speed variability.',

    'preprocessing': {
        'gps_alignment': {
            'method': 'Iterative Closest Point (ICP)',
            'reference': 'Liu et al. (2019) [8]',
            'note': 'Passes with incorrect GPS positions are removed'
        },
        'spatial_alignment': {
            'method': 'Spatial interpolation (acceleration as function of position, not time)',
            'reference': 'Lederman et al. (2017) [4]',
            'purpose': 'Reduce uncertainty from train speed variability'
        },
        'filtering': {
            'bandpass': None,
            'lowpass': None,
            'highpass': None,
            'filter_order': None,
            'note': 'No frequency-domain filtering reported in the paper'
        },
        'signal_averaging': {
            'window_m': 25,
            'purpose': 'Average raw acceleration over 25m track window to compute signal energy'
        }
    },

    'window_length': {
        'primary_track_portion_m': 250,
        'averaging_window_m': 25,
        'variants_tested_m': [250, 500, 1000, 1500],
        'window_overlap': None,
        'step': None
    },

    'features': {
        'type': 'signal_energy',
        'formula': 'f_n = mean(acceleration^2) at position x (spatially interpolated)',
        'description': 'Signal energy feature from Lederman et al. [4], robust to position uncertainty',
        'dimensionality_reduction': {
            'method': 'PCA',
            'n_components': 2,
            'explained_variance': '>95% with 2 components'
        },
        'feature_selection': {
            'method': 'Top 50 most discriminative indices',
            'criterion': 'Greatest difference from mean signal'
        },
        'triaxial_fusion_methods': [
            {
                'name': 'concatenation',
                'description': 'Concatenate 50 indices x 3 axes = 150 features, then PCA -> 2 components'
            },
            {
                'name': 'major_voting',
                'description': 'PCA per axis individually, final class by majority vote of 3 axes'
            }
        ],
        'spectrogram': None,
        'mel_spectrogram': None,
        'wavelet': None,
        'n_fft': None,
        'hop_length': None,
        'mel_bins': None
    },

    'image_parameters': None,
    'image_note': 'No spectrogram/CNN/deep learning used. Classical ML with hand-crafted signal-energy features only.',

    'label_generation': {
        'source': 'PAAC (Port Authority of Allegheny County) ground truth maintenance records',
        'location': 'Denise crossover and Glenbury crossover (manually matched to Google Maps)',
        'maintenance_types': ['tamping', 'surfacing'],
        'positive_label': 'Train passes within 2 months BEFORE maintenance work = "need maintenance"',
        'negative_label': 'Passes before the 2-month window = "no maintenance"',
        'sample_counts': {
            'tamping_only': 17,
            'surfacing_only': 14,
            'both_tamping_and_surfacing': 29,
            'no_maintenance': 27
        },
        'track_portion_m': 250,
        'note': 'Only ONE location used (Denise/Glenbury crossover). GPS coords of maintenance NOT in records — manually matched.'
    },

    'data_split': {
        'strategy': 'Random 80/20 split (train/validation)',
        'by_date': False,
        'by_track_segment': False,
        'by_train': 'Not specified',
        'train_ratio': 0.8,
        'val_ratio': 0.2,
        'test_ratio': 0.0,
        'cross_validation': 'k-fold CV (3 or 5 folds) on training set for hyperparameter tuning'
    },

    'baseline_model_knn': {
        'model': 'k-Nearest Neighbors (k-NN)',
        'k_values_tested': 'Cross-validated',
        'optimal_k': {
            'z_axis_vertical': 8,
            'x_axis_longitudinal': 7,
            'y_axis_transverse': 7,
            'uniaxial': 3,
            'triaxial_concat': 5,
            'triaxial_voting': 'varies per axis'
        },
        'distance_metric': 'Not explicitly stated (assumed Euclidean, scikit-learn default)',
        'note': 'k-NN is a lazy learner — not suitable for real-time classification'
    },

    'other_models': {
        'logistic_regression': {
            'penalty': 'L2',
            'C': 0.62,
            'C_tuning': '5-fold cross-validation',
            'train_acc': 0.72,
            'test_acc': 0.76
        },
        'svm': {
            'kernel': 'RBF',
            'C': 10.0,
            'gamma': 0.01,
            'tuning': '5-fold cross-validation',
            'train_acc': 0.74,
            'test_acc': 0.76
        }
    },

    'deep_learning_model': None,
    'deep_learning_note': 'No MobileNet, DenseNet, or any deep learning model used. Only classical ML (k-NN, Logistic Regression, SVM).',

    'multi_label_classification': {
        'methods': ['Binary Relevance', 'Chain Classifier', 'Label Powerset', 'ML-kNN'],
        'base_model': 'k-NN',
        'best_method': 'Chain Classifier',
        'best_test_exact_match': 0.72,
        'best_test_hamming_loss': 0.22,
        'ml_knn_package': 'scikit-multilearn (Szymanski & Kajdanowicz, 2017)'
    },

    'training_hyperparams': {
        'loss_function': None,
        'optimizer': None,
        'learning_rate': None,
        'lr_scheduler': None,
        'batch_size': None,
        'epochs': None,
        'early_stop': None,
        'note': 'Not applicable — classical ML models only (k-NN has no training; LR/SVM use convex optimization, not SGD)'
    },

    'evaluation_metrics': {
        'binary_classification': {
            'primary': 'Accuracy = (TP+TN)/(TP+TN+FP+FN)',
            'best_test_accuracy': 0.76,
            'best_config': 'Triaxial accelerometer (concatenation or major voting) with k-NN',
            'per_direction': {
                'vertical_z': 0.73,
                'longitudinal_x': 0.70,
                'transverse_y': 0.74
            }
        },
        'multi_label': {
            'exact_match_ratio': 'Fraction of samples with ALL labels correct (strict)',
            'hamming_loss': 'Fraction of individual labels incorrectly predicted',
            'best_exact_match': 0.72,
            'best_hamming_loss': 0.22
        },
        'track_length_impact': {
            '250m': 0.76,
            '500m': 0.72,
            '1000m': 0.72,
            '1500m': 0.50
        }
    },

    'experiment_repeats': {
        'n_runs': None,
        'random_seeds': None,
        'confidence_intervals': None,
        'statistical_tests': None,
        'note': 'No repeat experiments, uncertainty quantification, or statistical testing reported'
    },

    'pretrained_weights': None,
    'external_links': {
        'code_repository': None,
        'scikit_multilearn': 'https://github.com/scikit-multilearn/scikit-multilearn',
        'dr_train_paper_doi': '10.1038/s41597-019-0148-9',
        'arxiv_url': 'https://arxiv.org/abs/2405.09560'
    },

    'key_caveats': [
        'SAMPLING RATE DISCREPANCY: Paper says 1.6 kHz; your .mat files are 6400 Hz — verify sensor/version before reproducing.',
        'Only ONE track location studied (Denise/Glenbury crossover) — generalization to other locations unknown.',
        'Only ~87 total passes across all classes — very small dataset by modern standards.',
        'Maintenance GPS coordinates were manually matched from text descriptions, not authoritative GIS data.',
        'No deep learning, no spectrograms, no frequency-domain features — purely time-domain signal energy.',
        'No real-time capability due to GPS alignment preprocessing + lazy k-NN classifier.',
        'Paper does NOT report: filter parameters, window overlap/step, random seeds, statistical tests, pretrained weights.',
        'Transverse (y-axis) outperformed vertical (z-axis) for tamping/surfacing — contradicts common assumption that vertical is best.',
        'Key finding: 250m track window is optimal; accuracy drops to 50% at 1500m — precise localization matters.',
        'Speed correction not done via power-law model — spatial interpolation used instead to handle speed variability.'
    ]
}

out_path = r'd:/RAILWAY/workspace/region2/outputs/paper_params_2405.09560.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(params, f, indent=2, ensure_ascii=False)
print(f'Saved to: {out_path}')
print(f'Fields extracted: {len(params)}')
print(f'Fields with null/None: {sum(1 for v in params.values() if v is None)}')
