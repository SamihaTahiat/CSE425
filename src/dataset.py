# Dataset module
import os
import torch
import librosa
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class HybridMusicDataset(Dataset):
    """Dataset for hybrid language music with audio and lyrics"""
    
    def __init__(self, audio_root, metadata_path, 
                 sr=22050, duration=30, n_mfcc=40, 
                 use_spectrogram=False, n_fft=2048, hop_length=512):
        """
        Args:
            audio_root: Root directory containing language folders
            metadata_path: Path to metadata CSV
            sr: Sample rate
            duration: Duration to load (seconds)
            n_mfcc: Number of MFCC coefficients
            use_spectrogram: If True, also extract mel-spectrogram
            n_fft: FFT window size
            hop_length: Hop length for STFT
        """
        self.audio_root = audio_root
        self.sr = sr
        self.duration = duration
        self.n_mfcc = n_mfcc
        self.use_spectrogram = use_spectrogram
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        # Load metadata if available
        self.metadata = None
        if os.path.exists(metadata_path):
            self.metadata = pd.read_csv(metadata_path)
            print(f"Loaded metadata with {len(self.metadata)} entries")
        
        # Scan audio files
        self.audio_files = []
        self.labels = []
        self.languages = []
        
        self._scan_audio_files()
        
    def _scan_audio_files(self):
        """Scan directory structure for audio files"""
        print("Scanning audio files...")
        
        for lang_folder in os.listdir(self.audio_root):
            lang_path = os.path.join(self.audio_root, lang_folder)
            if not os.path.isdir(lang_path):
                continue
                
            # Extract language (Bangla or English)
            language = 'Bangla' if 'Bangla' in lang_folder else 'English'
            
            # Iterate through genre folders
            for genre_folder in os.listdir(lang_path):
                genre_path = os.path.join(lang_path, genre_folder)
                if not os.path.isdir(genre_path):
                    continue
                
                # Iterate through audio files
                for audio_file in os.listdir(genre_path):
                    if audio_file.endswith(('.wav', '.mp3', '.flac')):
                        file_path = os.path.join(genre_path, audio_file)
                        self.audio_files.append(file_path)
                        self.labels.append(genre_folder)
                        self.languages.append(language)
        
        print(f"Found {len(self.audio_files)} audio files")
        print(f"Languages: {set(self.languages)}")
        print(f"Genres: {set(self.labels)}")
        
    def _load_audio(self, filepath):
        """Load and preprocess audio file"""
        try:
            # Load audio
            y, _ = librosa.load(filepath, sr=self.sr, duration=self.duration)
            
            # Pad or trim to fixed length
            target_length = self.sr * self.duration
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)), mode='constant')
            else:
                y = y[:target_length]
                
            return y
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return np.zeros(self.sr * self.duration)
    
    def extract_mfcc(self, y):
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=self.n_mfcc,
                                    n_fft=self.n_fft, hop_length=self.hop_length)
        # Average over time to get fixed-size representation
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        return np.concatenate([mfcc_mean, mfcc_std])
    
    def extract_spectrogram(self, y):
        """Extract mel-spectrogram"""
        mel_spec = librosa.feature.melspectrogram(y=y, sr=self.sr, 
                                                   n_fft=self.n_fft, 
                                                   hop_length=self.hop_length,
                                                   n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        """Get item by index"""
        filepath = self.audio_files[idx]
        label = self.labels[idx]
        language = self.languages[idx]
        
        # Load audio
        y = self._load_audio(filepath)
        
        # Extract features
        mfcc_features = self.extract_mfcc(y)
        
        sample = {
            'mfcc': torch.FloatTensor(mfcc_features),
            'label': label,
            'language': language,
            'filepath': filepath
        }
        
        if self.use_spectrogram:
            mel_spec = self.extract_spectrogram(y)
            sample['spectrogram'] = torch.FloatTensor(mel_spec)
        
        return sample


def prepare_dataset_features(dataset, use_spectrogram=False):
    """Extract all features from dataset for clustering"""
    print("Extracting features from dataset...")
    
    features_list = []
    labels_list = []
    languages_list = []
    filepaths_list = []
    
    for i in tqdm(range(len(dataset))):
        sample = dataset[i]
        
        if use_spectrogram and 'spectrogram' in sample:
            # Flatten spectrogram for basic VAE
            spec = sample['spectrogram'].numpy()
            features_list.append(spec.flatten())
        else:
            features_list.append(sample['mfcc'].numpy())
            
        labels_list.append(sample['label'])
        languages_list.append(sample['language'])
        filepaths_list.append(sample['filepath'])
    
    features = np.array(features_list)
    
    return {
        'features': features,
        'labels': labels_list,
        'languages': languages_list,
        'filepaths': filepaths_list
    }


class SpectrogramDataset(Dataset):
    """Dataset that returns spectrograms for convolutional VAE"""
    
    def __init__(self, audio_root, metadata_path=None, 
                 sr=22050, duration=10, n_mels=128, n_fft=2048, hop_length=512):
        self.audio_root = audio_root
        self.sr = sr
        self.duration = duration
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        
        # Scan audio files
        self.audio_files = []
        self.labels = []
        self.languages = []
        self._scan_audio_files()
        
    def _scan_audio_files(self):
        """Scan directory structure for audio files"""
        for lang_folder in os.listdir(self.audio_root):
            lang_path = os.path.join(self.audio_root, lang_folder)
            if not os.path.isdir(lang_path):
                continue
                
            language = 'Bangla' if 'Bangla' in lang_folder else 'English'
            
            for genre_folder in os.listdir(lang_path):
                genre_path = os.path.join(lang_path, genre_folder)
                if not os.path.isdir(genre_path):
                    continue
                
                for audio_file in os.listdir(genre_path):
                    if audio_file.endswith(('.wav', '.mp3', '.flac')):
                        file_path = os.path.join(genre_path, audio_file)
                        self.audio_files.append(file_path)
                        self.labels.append(genre_folder)
                        self.languages.append(language)
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        filepath = self.audio_files[idx]
        
        try:
            y, _ = librosa.load(filepath, sr=self.sr, duration=self.duration)
            target_length = self.sr * self.duration
            
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)), mode='constant')
            else:
                y = y[:target_length]
            
            # Extract mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=y, sr=self.sr, n_fft=self.n_fft, 
                hop_length=self.hop_length, n_mels=self.n_mels
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalize to [0, 1]
            mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
            
            # Add channel dimension
            mel_spec_db = mel_spec_db[np.newaxis, :, :]
            
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            # Return zero spectrogram
            time_steps = int(np.ceil((self.sr * self.duration) / self.hop_length))
            mel_spec_db = np.zeros((1, self.n_mels, time_steps))
        
        return {
            'spectrogram': torch.FloatTensor(mel_spec_db),
            'label': self.labels[idx],
            'language': self.languages[idx],
            'filepath': filepath
        }