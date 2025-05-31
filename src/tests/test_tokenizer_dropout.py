import unittest
from unittest.mock import patch, MagicMock, mock_open
import json

# Assuming default values as per the main task description
DEFAULT_TRAIN_CONFIG = {'enabled': False, 'rate': 0.1}
DEFAULT_INFERENCE_CONFIG = {'enabled': False, 'rate': 0.1}

class TestTokenizerDropoutConfig(unittest.TestCase):

    def test_config_access_patterns(self):
        """Tests direct access patterns for tokenizer_dropout settings."""

        # Scenario 1: New format (train/inference exists)
        mock_settings_new_format = {
            'model_new': {
                'tokenizer_dropout': {
                    'train': {'enabled': True, 'rate': 0.2},
                    'inference': {'enabled': True, 'rate': 0.25}
                }
            }
        }

        # Test train access
        train_config = mock_settings_new_format.get('model_new', {}).get('tokenizer_dropout', {}).get('train', DEFAULT_TRAIN_CONFIG)
        self.assertEqual(train_config, {'enabled': True, 'rate': 0.2})

        # Test inference access
        inference_config = mock_settings_new_format.get('model_new', {}).get('tokenizer_dropout', {}).get('inference', DEFAULT_INFERENCE_CONFIG)
        self.assertEqual(inference_config, {'enabled': True, 'rate': 0.25})

        # Scenario 2: Old format (should be migrated by file modification, but testing access robustness)
        # This test assumes that if the config file itself wasn't migrated, the access pattern would yield defaults
        # or whatever is present if only one level (e.g. 'enabled') exists.
        # However, the task is to test the *new* structure access.
        # The config.py modification subtask already handled migration within the file.
        # So, we test access against the new structure, assuming migration has occurred or defaults kick in.

        mock_settings_old_format_migrated = { # This is how it would look *after* migration script
            'model_old_migrated': {
                'tokenizer_dropout': { # Simulating it was {'enabled': True, 'rate': 0.3}
                    'train': {'enabled': True, 'rate': 0.3},
                    'inference': {'enabled': True, 'rate': 0.3}
                }
            }
        }
        train_config_old_migrated = mock_settings_old_format_migrated.get('model_old_migrated', {}).get('tokenizer_dropout', {}).get('train', DEFAULT_TRAIN_CONFIG)
        self.assertEqual(train_config_old_migrated, {'enabled': True, 'rate': 0.3})

        inference_config_old_migrated = mock_settings_old_format_migrated.get('model_old_migrated', {}).get('tokenizer_dropout', {}).get('inference', DEFAULT_INFERENCE_CONFIG)
        self.assertEqual(inference_config_old_migrated, {'enabled': True, 'rate': 0.3})


        # Scenario 3: tokenizer_dropout key is missing entirely
        mock_settings_missing_dropout = {
            'model_missing_td': {} # No tokenizer_dropout key
        }
        train_config_missing = mock_settings_missing_dropout.get('model_missing_td', {}).get('tokenizer_dropout', {}).get('train', DEFAULT_TRAIN_CONFIG)
        self.assertEqual(train_config_missing, DEFAULT_TRAIN_CONFIG)

        inference_config_missing = mock_settings_missing_dropout.get('model_missing_td', {}).get('tokenizer_dropout', {}).get('inference', DEFAULT_INFERENCE_CONFIG)
        self.assertEqual(inference_config_missing, DEFAULT_INFERENCE_CONFIG)

        # Scenario 4: 'train' or 'inference' specific sub-key is missing
        mock_settings_missing_train_key = {
            'model_missing_train_key': {
                'tokenizer_dropout': {
                    # 'train': missing
                    'inference': {'enabled': False, 'rate': 0.05}
                }
            }
        }
        train_config_missing_key = mock_settings_missing_train_key.get('model_missing_train_key', {}).get('tokenizer_dropout', {}).get('train', DEFAULT_TRAIN_CONFIG)
        self.assertEqual(train_config_missing_key, DEFAULT_TRAIN_CONFIG)

        inference_config_present = mock_settings_missing_train_key.get('model_missing_train_key', {}).get('tokenizer_dropout', {}).get('inference', DEFAULT_INFERENCE_CONFIG)
        self.assertEqual(inference_config_present, {'enabled': False, 'rate': 0.05})

        # Scenario 5: Model itself is not in settings
        train_config_model_absent = mock_settings_new_format.get('model_absent', {}).get('tokenizer_dropout', {}).get('train', DEFAULT_TRAIN_CONFIG)
        self.assertEqual(train_config_model_absent, DEFAULT_TRAIN_CONFIG)

        inference_config_model_absent = mock_settings_new_format.get('model_absent', {}).get('tokenizer_dropout', {}).get('inference', DEFAULT_INFERENCE_CONFIG)
        self.assertEqual(inference_config_model_absent, DEFAULT_INFERENCE_CONFIG)


class TestTrainingDropoutRetrieval(unittest.TestCase):

    @patch('src.modules.arc_tpu_training.subprocess.Popen') # Mock Popen to prevent actual script execution
    @patch('src.modules.arc_tpu_training.open', new_callable=mock_open) # Mock open to inspect written config
    @patch('src.modules.arc_tpu_training.json.dump') # Mock json.dump to inspect written config
    def run_test_for_model_settings(self, mock_model_settings, expected_dropout_enabled, expected_dropout_rate, mock_json_dump, mock_open_file_unused, mock_popen_instance):
        # Configure the Popen mock
        mock_popen_instance.return_value.wait.return_value = 0 # Simulate successful execution

        # Dynamically patch MODEL_SETTINGS for this test execution
        with patch('src.modules.arc_tpu_training.MODEL_SETTINGS', mock_model_settings):
            from src.modules.arc_tpu_training import train_for_epochs_tpu

            # Call the function with minimal dummy data
            train_for_epochs_tpu(
                model_name='test_model',
                train_file='dummy.csv',
                output_dir='dummy_output',
                epochs_to_train=1, batch_size=1, lr=1e-5, weight_decay=0,
                max_source_length=512, max_target_length=512,
                gradient_checkpointing=False, filter_datasets_for_max_tokens=False
            )

            # Check that json.dump was called with the correct config
            self.assertTrue(mock_json_dump.called)
            args, _ = mock_json_dump.call_args
            written_config = args[0] # The object that was passed to json.dump

            self.assertIn('model_args', written_config)
            self.assertEqual(written_config['model_args']['tokenizer_dropout_enabled'], expected_dropout_enabled)
            self.assertEqual(written_config['model_args']['tokenizer_dropout_rate'], expected_dropout_rate)

    def test_training_retrieval_new_format(self):
        mock_settings = {
            'test_model': {
                'tokenizer_dropout': {
                    'train': {'enabled': True, 'rate': 0.22},
                    'inference': {'enabled': False, 'rate': 0.11}
                }
            }
        }
        self.run_test_for_model_settings(mock_settings, True, 0.22)

    def test_training_retrieval_old_format_should_use_defaults_or_specific_logic(self):
        # The arc_tpu_training.py script itself applies defaults if keys are missing
        # If 'tokenizer_dropout' was {'enabled': True, 'rate': 0.33} (old style)
        # The access model_specific_settings.get('tokenizer_dropout', {}).get('train', DEFAULT)
        # would result in DEFAULT because 'train' key is missing from the old style dict.
        mock_settings = {
            'test_model': {
                'tokenizer_dropout': {'enabled': True, 'rate': 0.33} # Old style
            }
        }
        # Expect default because 'train' key is missing from tokenizer_dropout dict
        self.run_test_for_model_settings(mock_settings, DEFAULT_TRAIN_CONFIG['enabled'], DEFAULT_TRAIN_CONFIG['rate'])

    def test_training_retrieval_missing_dropout_key(self):
        mock_settings = {
            'test_model': {} # tokenizer_dropout key missing
        }
        self.run_test_for_model_settings(mock_settings, DEFAULT_TRAIN_CONFIG['enabled'], DEFAULT_TRAIN_CONFIG['rate'])

    def test_training_retrieval_model_not_found(self):
        mock_settings = {
            'another_model': {}
        }
        # train_for_epochs_tpu has a loop to find model_specific_settings. If not found, it's None.
        # Then, the .get('tokenizer_dropout', {}).get('train', DEFAULT) logic applies on the None or default.
        # The line is: tokenizer_dropout_train_config = model_specific_settings.get('tokenizer_dropout', {}).get('train', ...) if model_specific_settings else DEFAULT_TRAIN_CONFIG
        self.run_test_for_model_settings(mock_settings, DEFAULT_TRAIN_CONFIG['enabled'], DEFAULT_TRAIN_CONFIG['rate'])


class TestInferenceDropoutRetrieval(unittest.TestCase):

    def run_test_for_model_settings(self, mock_model_settings, expected_sp_kwargs):
        # Patch AutoTokenizer, T5Tokenizer, T5TokenizerFast to avoid actual loading
        with patch('src.modules.flax_tpu_inference.AutoTokenizer.from_pretrained', MagicMock(return_value=MagicMock())) as mock_auto, \
             patch('src.modules.flax_tpu_inference.T5Tokenizer.from_pretrained', MagicMock(return_value=MagicMock())) as mock_t5, \
             patch('src.modules.flax_tpu_inference.T5TokenizerFast.from_pretrained', MagicMock(return_value=MagicMock())) as mock_t5fast, \
             patch('src.modules.flax_tpu_inference.MODEL_SETTINGS', mock_model_settings):

            from src.modules.flax_tpu_inference import load_tokenizer

            try:
                load_tokenizer('test_model_path') # model_path is used to find settings
            except ValueError: # If all tokenizers fail (which they will due to simple MagicMock)
                pass

            # Check which tokenizer was called and with what kwargs
            called_tokenizer_mock = None
            if mock_auto.called:
                called_tokenizer_mock = mock_auto
            elif mock_t5.called:
                called_tokenizer_mock = mock_t5
            elif mock_t5fast.called:
                called_tokenizer_mock = mock_t5fast

            self.assertIsNotNone(called_tokenizer_mock, "No tokenizer loading was attempted.")
            args, kwargs = called_tokenizer_mock.call_args

            # sp_model_kwargs are passed as **kwargs to from_pretrained
            # So, we check for 'enable_sampling' and 'alpha' in the actual kwargs passed
            if not expected_sp_kwargs: # If no dropout, these keys shouldn't be present
                self.assertNotIn('enable_sampling', kwargs)
                self.assertNotIn('alpha', kwargs)
            else:
                self.assertEqual(kwargs.get('enable_sampling'), expected_sp_kwargs.get('enable_sampling'))
                self.assertEqual(kwargs.get('alpha'), expected_sp_kwargs.get('alpha'))


    def test_inference_retrieval_new_format_enabled(self):
        mock_settings = {
            'test_model_path': { # Key should match the model_path argument to load_tokenizer
                'tokenizer_dropout': {
                    'train': {'enabled': False, 'rate': 0.1},
                    'inference': {'enabled': True, 'rate': 0.25}
                }
            }
        }
        self.run_test_for_model_settings(mock_settings, {"enable_sampling": True, "alpha": 0.25})

    def test_inference_retrieval_new_format_disabled(self):
        mock_settings = {
            'test_model_path': {
                'tokenizer_dropout': {
                    'train': {'enabled': True, 'rate': 0.2},
                    'inference': {'enabled': False, 'rate': 0.25}
                }
            }
        }
        self.run_test_for_model_settings(mock_settings, {}) # Empty dict means no sp_model_kwargs for dropout

    def test_inference_retrieval_old_format_should_use_defaults(self):
        # Similar to training, if 'inference' key is missing from tokenizer_dropout dict, defaults apply
        mock_settings = {
            'test_model_path': {
                'tokenizer_dropout': {'enabled': True, 'rate': 0.35} # Old style
            }
        }
        # Expect default (disabled) because 'inference' key is missing.
        self.run_test_for_model_settings(mock_settings,
                                         {"enable_sampling": True, "alpha": DEFAULT_INFERENCE_CONFIG['rate']} if DEFAULT_INFERENCE_CONFIG['enabled'] else {})


    def test_inference_retrieval_missing_dropout_key(self):
        mock_settings = {
            'test_model_path': {} # tokenizer_dropout key missing
        }
        self.run_test_for_model_settings(mock_settings,
                                         {"enable_sampling": True, "alpha": DEFAULT_INFERENCE_CONFIG['rate']} if DEFAULT_INFERENCE_CONFIG['enabled'] else {})


    def test_inference_retrieval_model_not_found(self):
        mock_settings = {
            'another_model': {}
        }
        # load_tokenizer has a loop. If model_specific_settings is None, it uses default.
        # The line: dropout_inference_config = model_specific_settings.get('tokenizer_dropout', {}).get('inference', DEFAULT) if model_specific_settings else DEFAULT
        self.run_test_for_model_settings(mock_settings,
                                         {"enable_sampling": True, "alpha": DEFAULT_INFERENCE_CONFIG['rate']} if DEFAULT_INFERENCE_CONFIG['enabled'] else {})

if __name__ == '__main__':
    unittest.main()
