import sys
import os
import json
import logging
import threading
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path

import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QTabWidget, QTextEdit, QPushButton, QLabel, QComboBox, 
                             QCheckBox, QSpinBox, QDoubleSpinBox, QProgressBar, 
                             QFileDialog, QMessageBox, QGroupBox, QSplitter, 
                             QFormLayout, QListWidget, QListWidgetItem, QLineEdit,
                             QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QTreeWidget, QTreeWidgetItem)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QProcess, QSettings
from PyQt5.QtGui import QFont, QPalette, QColor, QIcon
import requests

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ServerManager(QProcess):
    """Manages the FastAPI server process"""
    
    server_output = pyqtSignal(str)
    server_status = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.server_process = None
        self.is_running = False
        self.port = 8000
        
    def start_server(self, python_executable="python"):
        """Start the FastAPI server"""
        try:
            # Check if the server exists
            project = Path(__file__).resolve().parent
            if not (project / "Backend" / "main.py").exists():
                self.server_output.emit("ERROR: Backend/main.py not found. Please ensure the server file exists.")
                return False
                
            self.server_output.emit("Starting Junaya AI Server...")
            self.server_status.emit("starting")
            
            # Start the server process
            # The server uses relative imports, so it must be started as a module
            self.setWorkingDirectory(str(project))
            self.start(python_executable, ["-m", "Backend.main"])
            self.is_running = True
            self.server_status.emit("running")
            return True
            
        except Exception as e:
            self.server_output.emit(f"Error starting server: {str(e)}")
            self.server_status.emit("error")
            return False
    
    def stop_server(self):
        """Stop the server"""
        if self.is_running:
            self.terminate()
            self.waitForFinished(5000)
            self.is_running = False
            self.server_status.emit("stopped")
            self.server_output.emit("Server stopped")
    
    def read_output(self):
        """Read server output"""
        if self.is_running:
            data = self.readAllStandardOutput().data().decode()
            if data:
                self.server_output.emit(data)
    
    def read_error(self):
        """Read server errors"""
        if self.is_running:
            data = self.readAllStandardError().data().decode()
            if data:
                self.server_output.emit(f"ERROR: {data}")

class ModelManager:
    """Manages AI models including downloading, loading, and training"""
    
    def __init__(self):
        self.available_models = {
            "DialoGPT-medium": "microsoft/DialoGPT-medium",
            "DialoGPT-large": "microsoft/DialoGPT-large", 
            "BlenderBot-400M": "facebook/blenderbot-400M-distill",
            "GPT-2 Medium": "gpt2-medium",
            "GPT-2 Large": "gpt2-large"
        }
        self.loaded_models = {}
        self.current_model = None
        
    def get_local_models(self):
        """Get list of locally available models"""
        local_models = []
        models_dir = Path("models")
        if models_dir.exists():
            for model_dir in models_dir.iterdir():
                if model_dir.is_dir():
                    local_models.append(model_dir.name)
        return local_models
    
    def download_model(self, model_name, progress_callback=None):
        """Download a model from HuggingFace"""
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import os
        
        try:
            if progress_callback:
                progress_callback(f"Starting download of {model_name}...")
            
            model_path = self.available_models.get(model_name, model_name)
            
            # Create models directory
            os.makedirs("models", exist_ok=True)
            local_path = f"models/{model_name}"
            
            if progress_callback:
                progress_callback(f"Downloading tokenizer...")
            
            # Download tokenizer and model
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            if progress_callback:
                progress_callback(f"Downloading model...")
            
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            
            if progress_callback:
                progress_callback(f"Saving model locally...")
            
            # Save locally
            tokenizer.save_pretrained(local_path)
            model.save_pretrained(local_path)
            
            if progress_callback:
                progress_callback(f"Model {model_name} downloaded successfully!")
            
            return True, local_path
            
        except Exception as e:
            if progress_callback:
                progress_callback(f"Error downloading model: {str(e)}")
            return False, str(e)
    
    def load_model(self, model_path, progress_callback=None):
        """Load a model from local path"""
        try:
            if progress_callback:
                progress_callback(f"Loading model from {model_path}...")
            
            from transformers import AutoTokenizer, AutoModelForCausalLM
            
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            model_info = {
                'tokenizer': tokenizer,
                'model': model,
                'path': model_path,
                'loaded_at': datetime.now()
            }
            
            model_name = Path(model_path).name
            self.loaded_models[model_name] = model_info
            self.current_model = model_name
            
            if progress_callback:
                progress_callback(f"Model {model_name} loaded successfully!")
            
            return True
            
        except Exception as e:
            if progress_callback:
                progress_callback(f"Error loading model: {str(e)}")
            return False

class TrainingManager:
    """Manages model training and fine-tuning"""
    
    def __init__(self):
        self.training_process = None
        self.is_training = False
        
    def prepare_training_data(self, conversations, output_path):
        """Prepare training data from conversations"""
        try:
            training_data = []
            for conv in conversations:
                if len(conv) >= 2:
                    # Simple format: input-output pairs
                    training_data.append({
                        "input": conv[0],
                        "output": conv[1]
                    })
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(training_data, f, indent=2)
            
            return True
        except Exception as e:
            logging.error(f"Error preparing training data: {e}")
            return False
    
    def start_training(self, base_model, training_data_path, output_dir, 
                      epochs=3, batch_size=4, learning_rate=5e-5,
                      progress_callback=None):
        """Start model training"""
        try:
            # This would be replaced with actual training code
            # For now, we'll simulate training
            self.is_training = True
            
            def train_thread():
                try:
                    for epoch in range(epochs):
                        if progress_callback:
                            progress = (epoch / epochs) * 100
                            progress_callback(f"Epoch {epoch + 1}/{epochs}", progress)
                        
                        # Simulate training time
                        import time
                        time.sleep(2)
                    
                    if progress_callback:
                        progress_callback("Training completed!", 100)
                    
                    self.is_training = False
                    
                except Exception as e:
                    if progress_callback:
                        progress_callback(f"Training error: {str(e)}", 0)
                    self.is_training = False
            
            thread = threading.Thread(target=train_thread)
            thread.daemon = True
            thread.start()
            
            return True
            
        except Exception as e:
            if progress_callback:
                progress_callback(f"Error starting training: {str(e)}", 0)
            return False

class ServerControlWidget(QWidget):
    """Widget for controlling the FastAPI server"""
    
    def __init__(self, server_manager):
        super().__init__()
        self.server_manager = server_manager
        self.setup_ui()
        self.setup_connections()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        
        # Server status group
        status_group = QGroupBox("Server Status")
        status_layout = QVBoxLayout()
        
        # Status indicators
        status_indicator_layout = QHBoxLayout()
        self.status_label = QLabel("Server Status: Stopped")
        self.status_label.setStyleSheet("font-weight: bold; color: red;")
        status_indicator_layout.addWidget(self.status_label)
        
        self.port_label = QLabel("Port: 8000")
        status_indicator_layout.addWidget(self.port_label)
        
        status_layout.addLayout(status_indicator_layout)
        
        # Control buttons
        control_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("Start Server")
        self.start_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; }")
        control_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("Stop Server")
        self.stop_btn.setStyleSheet("QPushButton { background-color: #f44336; color: white; }")
        self.stop_btn.setEnabled(False)
        control_layout.addWidget(self.stop_btn)
        
        self.open_browser_btn = QPushButton("Open in Browser")
        self.open_browser_btn.setEnabled(False)
        control_layout.addWidget(self.open_browser_btn)
        
        status_layout.addLayout(control_layout)
        status_group.setLayout(status_layout)
        layout.addWidget(status_group)
        
        # Server output
        output_group = QGroupBox("Server Output")
        output_layout = QVBoxLayout()
        
        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        self.output_text.setMaximumHeight(200)
        output_layout.addWidget(self.output_text)
        
        output_group.setLayout(output_layout)
        layout.addWidget(output_group)
        
        # Quick links
        links_group = QGroupBox("Quick Access")
        links_layout = QHBoxLayout()
        
        self.main_interface_btn = QPushButton("Main Interface")
        self.main_interface_btn.clicked.connect(lambda: self.open_browser("/"))
        links_layout.addWidget(self.main_interface_btn)
        
        self.voice_chat_btn = QPushButton("Voice Chat")
        self.voice_chat_btn.clicked.connect(lambda: self.open_browser("/voice-chat"))
        links_layout.addWidget(self.voice_chat_btn)
        
        self.api_docs_btn = QPushButton("API Docs")
        self.api_docs_btn.clicked.connect(lambda: self.open_browser("/docs"))
        links_layout.addWidget(self.api_docs_btn)
        
        links_group.setLayout(links_layout)
        layout.addWidget(links_group)
        
        self.setLayout(layout)
        
    def setup_connections(self):
        self.start_btn.clicked.connect(self.start_server)
        self.stop_btn.clicked.connect(self.stop_server)
        self.open_browser_btn.clicked.connect(lambda: self.open_browser("/"))
        
        self.server_manager.server_output.connect(self.update_output)
        self.server_manager.server_status.connect(self.update_status)
        
    def start_server(self):
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.open_browser_btn.setEnabled(False)
        self.server_manager.start_server()
        
    def stop_server(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.open_browser_btn.setEnabled(False)
        self.server_manager.stop_server()
        
    def update_output(self, text):
        self.output_text.append(text)
        
    def update_status(self, status):
        if status == "running":
            self.status_label.setText("Server Status: Running")
            self.status_label.setStyleSheet("font-weight: bold; color: green;")
            self.open_browser_btn.setEnabled(True)
        elif status == "stopped":
            self.status_label.setText("Server Status: Stopped")
            self.status_label.setStyleSheet("font-weight: bold; color: red;")
        elif status == "starting":
            self.status_label.setText("Server Status: Starting...")
            self.status_label.setStyleSheet("font-weight: bold; color: orange;")
        else:
            self.status_label.setText("Server Status: Error")
            self.status_label.setStyleSheet("font-weight: bold; color: red;")
            
    def open_browser(self, path=""):
        url = f"http://localhost:{self.server_manager.port}{path}"
        webbrowser.open(url)

class ModelManagementWidget(QWidget):
    """Widget for managing AI models"""
    
    def __init__(self, model_manager):
        super().__init__()
        self.model_manager = model_manager
        self.setup_ui()
        self.refresh_models()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        
        # Model selection group
        selection_group = QGroupBox("Model Selection")
        selection_layout = QFormLayout()
        
        # Model type selection
        self.model_type_combo = QComboBox()
        self.model_type_combo.addItems(["HuggingFace Model", "Local Model"])
        selection_layout.addRow("Model Type:", self.model_type_combo)
        
        # HuggingFace models
        self.hf_model_combo = QComboBox()
        self.hf_model_combo.addItems(list(self.model_manager.available_models.keys()))
        selection_layout.addRow("HuggingFace Model:", self.hf_model_combo)
        
        # Local models
        self.local_model_combo = QComboBox()
        selection_layout.addRow("Local Model:", self.local_model_combo)
        
        # Model path
        self.model_path_edit = QLineEdit()
        self.browse_path_btn = QPushButton("Browse")
        path_layout = QHBoxLayout()
        path_layout.addWidget(self.model_path_edit)
        path_layout.addWidget(self.browse_path_btn)
        selection_layout.addRow("Model Path:", path_layout)
        
        selection_group.setLayout(selection_layout)
        layout.addWidget(selection_group)
        
        # Model actions
        actions_group = QGroupBox("Model Actions")
        actions_layout = QHBoxLayout()
        
        self.download_btn = QPushButton("Download Model")
        self.download_btn.setStyleSheet("QPushButton { background-color: #2196F3; color: white; }")
        actions_layout.addWidget(self.download_btn)
        
        self.load_btn = QPushButton("Load Model")
        self.load_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; }")
        actions_layout.addWidget(self.load_btn)
        
        self.unload_btn = QPushButton("Unload Model")
        self.unload_btn.setStyleSheet("QPushButton { background-color: #ff9800; color: white; }")
        actions_layout.addWidget(self.unload_btn)
        
        actions_group.setLayout(actions_layout)
        layout.addWidget(actions_group)
        
        # Download progress
        self.download_progress = QProgressBar()
        self.download_progress.setVisible(False)
        layout.addWidget(self.download_progress)
        
        self.download_status = QLabel()
        layout.addWidget(self.download_status)
        
        # Loaded models list
        loaded_group = QGroupBox("Loaded Models")
        loaded_layout = QVBoxLayout()
        
        self.loaded_models_list = QListWidget()
        loaded_layout.addWidget(self.loaded_models_list)
        
        loaded_group.setLayout(loaded_layout)
        layout.addWidget(loaded_group)
        
        # Model info
        info_group = QGroupBox("Model Information")
        info_layout = QFormLayout()
        
        self.model_name_label = QLabel("No model loaded")
        info_layout.addRow("Model Name:", self.model_name_label)
        
        self.model_path_label = QLabel("No path")
        info_layout.addRow("Model Path:", self.model_path_label)
        
        self.model_status_label = QLabel("Not loaded")
        info_layout.addRow("Status:", self.model_status_label)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        self.setLayout(layout)
        
        # Connect signals
        self.setup_connections()
        
    def setup_connections(self):
        self.model_type_combo.currentTextChanged.connect(self.on_model_type_changed)
        self.browse_path_btn.clicked.connect(self.browse_model_path)
        self.download_btn.clicked.connect(self.download_model)
        self.load_btn.clicked.connect(self.load_model)
        self.unload_btn.clicked.connect(self.unload_model)
        self.loaded_models_list.currentItemChanged.connect(self.on_model_selected)
        
    def on_model_type_changed(self, model_type):
        self.hf_model_combo.setVisible(model_type == "HuggingFace Model")
        self.local_model_combo.setVisible(model_type == "Local Model")
        self.model_path_edit.setVisible(model_type == "Local Model")
        self.browse_path_btn.setVisible(model_type == "Local Model")
        self.download_btn.setVisible(model_type == "HuggingFace Model")
        
    def browse_model_path(self):
        path = QFileDialog.getExistingDirectory(self, "Select Model Directory")
        if path:
            self.model_path_edit.setText(path)
            
    def refresh_models(self):
        """Refresh local models list"""
        self.local_model_combo.clear()
        local_models = self.model_manager.get_local_models()
        self.local_model_combo.addItems(local_models)
        
        # Refresh loaded models list
        self.loaded_models_list.clear()
        for model_name in self.model_manager.loaded_models.keys():
            item = QListWidgetItem(model_name)
            if model_name == self.model_manager.current_model:
                item.setBackground(QColor(144, 238, 144))  # Light green
            self.loaded_models_list.addItem(item)
            
    def download_model(self):
        model_name = self.hf_model_combo.currentText()
        
        def progress_callback(message):
            self.download_status.setText(message)
            
        def download_thread():
            success, result = self.model_manager.download_model(model_name, progress_callback)
            if success:
                QMessageBox.information(self, "Success", f"Model {model_name} downloaded successfully!")
                self.refresh_models()
            else:
                QMessageBox.critical(self, "Error", f"Failed to download model: {result}")
                
        thread = threading.Thread(target=download_thread)
        thread.daemon = True
        thread.start()
        
    def load_model(self):
        if self.model_type_combo.currentText() == "HuggingFace Model":
            model_name = self.hf_model_combo.currentText()
            model_path = f"models/{model_name}"
        else:
            if self.local_model_combo.currentText():
                model_name = self.local_model_combo.currentText()
                model_path = f"models/{model_name}"
            else:
                model_path = self.model_path_edit.text()
                
        if not model_path or not os.path.exists(model_path):
            QMessageBox.warning(self, "Error", "Please select a valid model path")
            return
            
        def progress_callback(message):
            self.download_status.setText(message)
            
        def load_thread():
            success = self.model_manager.load_model(model_path, progress_callback)
            if success:
                self.refresh_models()
                QMessageBox.information(self, "Success", "Model loaded successfully!")
            else:
                QMessageBox.critical(self, "Error", "Failed to load model")
                
        thread = threading.Thread(target=load_thread)
        thread.daemon = True
        thread.start()
        
    def unload_model(self):
        current_item = self.loaded_models_list.currentItem()
        if current_item:
            model_name = current_item.text()
            if model_name in self.model_manager.loaded_models:
                del self.model_manager.loaded_models[model_name]
                if self.model_manager.current_model == model_name:
                    self.model_manager.current_model = None
                self.refresh_models()
                QMessageBox.information(self, "Success", f"Model {model_name} unloaded")
                
    def on_model_selected(self, current, previous):
        if current:
            model_name = current.text()
            if model_name in self.model_manager.loaded_models:
                model_info = self.model_manager.loaded_models[model_name]
                self.model_name_label.setText(model_name)
                self.model_path_label.setText(model_info['path'])
                self.model_status_label.setText("Loaded")

class TrainingWidget(QWidget):
    """Widget for model training and fine-tuning"""
    
    def __init__(self, training_manager):
        super().__init__()
        self.training_manager = training_manager
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        
        # Training configuration
        config_group = QGroupBox("Training Configuration")
        config_layout = QFormLayout()
        
        self.base_model_combo = QComboBox()
        config_layout.addRow("Base Model:", self.base_model_combo)
        
        self.training_data_edit = QLineEdit()
        self.browse_data_btn = QPushButton("Browse")
        data_layout = QHBoxLayout()
        data_layout.addWidget(self.training_data_edit)
        data_layout.addWidget(self.browse_data_btn)
        config_layout.addRow("Training Data:", data_layout)
        
        self.output_dir_edit = QLineEdit()
        self.browse_output_btn = QPushButton("Browse")
        output_layout = QHBoxLayout()
        output_layout.addWidget(self.output_dir_edit)
        output_layout.addWidget(self.browse_output_btn)
        config_layout.addRow("Output Directory:", output_layout)
        
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 100)
        self.epochs_spin.setValue(3)
        config_layout.addRow("Epochs:", self.epochs_spin)
        
        self.batch_size_spin = QSpinBox()
        self.batch_size_spin.setRange(1, 32)
        self.batch_size_spin.setValue(4)
        config_layout.addRow("Batch Size:", self.batch_size_spin)
        
        self.learning_rate_spin = QDoubleSpinBox()
        self.learning_rate_spin.setRange(0.00001, 0.01)
        self.learning_rate_spin.setValue(0.001)
        self.learning_rate_spin.setDecimals(5)
        config_layout.addRow("Learning Rate:", self.learning_rate_spin)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        
        # Training controls
        controls_group = QGroupBox("Training Controls")
        controls_layout = QHBoxLayout()
        
        self.start_training_btn = QPushButton("Start Training")
        self.start_training_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; }")
        controls_layout.addWidget(self.start_training_btn)
        
        self.stop_training_btn = QPushButton("Stop Training")
        self.stop_training_btn.setStyleSheet("QPushButton { background-color: #f44336; color: white; }")
        self.stop_training_btn.setEnabled(False)
        controls_layout.addWidget(self.stop_training_btn)
        
        controls_group.setLayout(controls_layout)
        layout.addWidget(controls_group)
        
        # Training progress
        progress_group = QGroupBox("Training Progress")
        progress_layout = QVBoxLayout()
        
        self.training_progress = QProgressBar()
        progress_layout.addWidget(self.training_progress)
        
        self.training_status = QLabel("Ready to train")
        progress_layout.addWidget(self.training_status)
        
        self.training_log = QTextEdit()
        self.training_log.setMaximumHeight(200)
        self.training_log.setReadOnly(True)
        progress_layout.addWidget(self.training_log)
        
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        
        self.setLayout(layout)
        
        # Connect signals
        self.setup_connections()
        
    def setup_connections(self):
        self.browse_data_btn.clicked.connect(self.browse_training_data)
        self.browse_output_btn.clicked.connect(self.browse_output_dir)
        self.start_training_btn.clicked.connect(self.start_training)
        self.stop_training_btn.clicked.connect(self.stop_training)
        
    def browse_training_data(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Training Data", "", "JSON Files (*.json);;All Files (*)")
        if path:
            self.training_data_edit.setText(path)
            
    def browse_output_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self.output_dir_edit.setText(path)
            
    def start_training(self):
        if not self.training_data_edit.text() or not os.path.exists(self.training_data_edit.text()):
            QMessageBox.warning(self, "Error", "Please select valid training data")
            return
            
        if not self.output_dir_edit.text():
            QMessageBox.warning(self, "Error", "Please select output directory")
            return
            
        def progress_callback(message, progress):
            self.training_status.setText(message)
            self.training_progress.setValue(int(progress))
            self.training_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
            
        success = self.training_manager.start_training(
            base_model=self.base_model_combo.currentText(),
            training_data_path=self.training_data_edit.text(),
            output_dir=self.output_dir_edit.text(),
            epochs=self.epochs_spin.value(),
            batch_size=self.batch_size_spin.value(),
            learning_rate=self.learning_rate_spin.value(),
            progress_callback=progress_callback
        )
        
        if success:
            self.start_training_btn.setEnabled(False)
            self.stop_training_btn.setEnabled(True)
            self.training_log.append("Training started...")
            
    def stop_training(self):
        self.training_manager.is_training = False
        self.start_training_btn.setEnabled(True)
        self.stop_training_btn.setEnabled(False)
        self.training_log.append("Training stopped by user")

class SystemMonitorWidget(QWidget):
    """Widget for system monitoring and diagnostics"""
    
    def __init__(self):
        super().__init__()
        self.setup_ui()
        self.setup_monitoring()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        
        # System info
        info_group = QGroupBox("System Information")
        info_layout = QFormLayout()
        
        self.cpu_label = QLabel("Checking...")
        info_layout.addRow("CPU Usage:", self.cpu_label)
        
        self.memory_label = QLabel("Checking...")
        info_layout.addRow("Memory Usage:", self.memory_label)
        
        self.gpu_label = QLabel("Checking...")
        info_layout.addRow("GPU Status:", self.gpu_label)
        
        self.disk_label = QLabel("Checking...")
        info_layout.addRow("Disk Space:", self.disk_label)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        # AI capabilities
        ai_group = QGroupBox("AI Capabilities")
        ai_layout = QFormLayout()
        
        self.ml_status_label = QLabel("Checking...")
        ai_layout.addRow("ML Libraries:", self.ml_status_label)
        
        self.torch_version_label = QLabel("Checking...")
        ai_layout.addRow("PyTorch Version:", self.torch_version_label)
        
        self.transformers_label = QLabel("Checking...")
        ai_layout.addRow("Transformers:", self.transformers_label)
        
        ai_group.setLayout(ai_layout)
        layout.addWidget(ai_group)
        
        # Performance metrics
        perf_group = QGroupBox("Performance Metrics")
        perf_layout = QVBoxLayout()
        
        self.metrics_text = QTextEdit()
        self.metrics_text.setReadOnly(True)
        self.metrics_text.setMaximumHeight(150)
        perf_layout.addWidget(self.metrics_text)
        
        perf_group.setLayout(perf_layout)
        layout.addWidget(perf_group)
        
        self.setLayout(layout)
        
    def setup_monitoring(self):
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_system_info)
        self.timer.start(2000)  # Update every 2 seconds
        self.update_system_info()
        
    def update_system_info(self):
        # CPU and Memory (simplified)
        try:
            import psutil
            cpu_percent = psutil.cpu_percent()
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            self.cpu_label.setText(f"{cpu_percent:.1f}%")
            self.memory_label.setText(f"{memory.percent:.1f}% used ({memory.used//1024//1024}MB / {memory.total//1024//1024}MB)")
            self.disk_label.setText(f"{disk.percent:.1f}% used")
            
        except ImportError:
            self.cpu_label.setText("psutil not available")
            self.memory_label.setText("psutil not available")
            self.disk_label.setText("psutil not available")
        
        # GPU info
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.memory_allocated(0) / 1024**3
            self.gpu_label.setText(f"Available ({gpu_count} devices)\n{gpu_name}\nMemory: {gpu_memory:.2f}GB")
        else:
            self.gpu_label.setText("Not available")
            
        # ML libraries
        try:
            import transformers
            self.ml_status_label.setText("Available")
            self.torch_version_label.setText(torch.__version__)
            self.transformers_label.setText(transformers.__version__)
        except ImportError:
            self.ml_status_label.setText("Not available")
            self.torch_version_label.setText("Not available")
            self.transformers_label.setText("Not available")

class AdvancedAIDialerWidget(QWidget):
    """Advanced AI Dialer interface"""
    
    def __init__(self):
        super().__init__()
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        
        # Title
        title_label = QLabel("🚀 Advanced AI Dialer Platform")
        title_label.setStyleSheet("font-size: 18pt; font-weight: bold; color: #2c3e50;")
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)
        
        # Description
        desc_label = QLabel(
            "Integrated AI-powered dialing system with voice processing, "
            "emotional intelligence, and real-time conversation analysis."
        )
        desc_label.setWordWrap(True)
        desc_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(desc_label)
        
        # Feature grid
        features_group = QGroupBox("Core Features")
        features_layout = QVBoxLayout()
        
        features = [
            "🎙️ Real-time Voice Processing",
            "🧠 Advanced AI Conversations", 
            "😊 Emotional Intelligence",
            "📊 Call Analytics & Reporting",
            "🔧 Vicidial Integration",
            "🤖 Multiple AI Model Support"
        ]
        
        for feature in features:
            feature_label = QLabel(feature)
            feature_label.setStyleSheet("font-size: 11pt; padding: 5px;")
            features_layout.addWidget(feature_label)
            
        features_group.setLayout(features_layout)
        layout.addWidget(features_group)
        
        # Quick actions
        actions_group = QGroupBox("Quick Actions")
        actions_layout = QHBoxLayout()
        
        self.launch_dialer_btn = QPushButton("Launch AI Dialer")
        self.launch_dialer_btn.setStyleSheet("QPushButton { background-color: #3498db; color: white; font-weight: bold; }")
        actions_layout.addWidget(self.launch_dialer_btn)
        
        self.import_leads_btn = QPushButton("Import Leads")
        actions_layout.addWidget(self.import_leads_btn)
        
        self.view_analytics_btn = QPushButton("View Analytics")
        actions_layout.addWidget(self.view_analytics_btn)
        
        actions_group.setLayout(actions_layout)
        layout.addWidget(actions_group)
        
        # Status
        status_group = QGroupBox("Dialer Status")
        status_layout = QFormLayout()
        
        self.dialer_status_label = QLabel("Ready")
        self.dialer_status_label.setStyleSheet("color: green; font-weight: bold;")
        status_layout.addRow("Status:", self.dialer_status_label)
        
        self.active_calls_label = QLabel("0")
        status_layout.addRow("Active Calls:", self.active_calls_label)
        
        self.processed_leads_label = QLabel("0")
        status_layout.addRow("Processed Leads:", self.processed_leads_label)
        
        status_group.setLayout(status_layout)
        layout.addWidget(status_group)
        
        self.setLayout(layout)
        
        # Connect signals
        self.launch_dialer_btn.clicked.connect(self.launch_dialer)
        
    def launch_dialer(self):
        QMessageBox.information(self, "AI Dialer", 
                               "The full AI Dialer interface would launch here with complete calling capabilities, "
                               "lead management, and real-time AI conversation processing.")

class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.settings = QSettings("JunayaAI", "AdvancedAIPlatform")
        self.server_manager = ServerManager()
        self.model_manager = ModelManager()
        self.training_manager = TrainingManager()
        
        self.setup_ui()
        self.load_settings()
        
    def setup_ui(self):
        self.setWindowTitle("🚀 Junaya Advanced AI Platform - Desktop Control Center")
        self.setGeometry(100, 100, 1400, 900)
        
        # Set window icon (if available)
        self.setWindowIcon(QIcon(":/icons/app_icon.png"))
        
        # Central widget with tabs
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Header
        header_label = QLabel("🧠 Junaya Advanced AI Platform - Desktop Control Center")
        header_label.setStyleSheet("font-size: 20pt; font-weight: bold; color: #2c3e50; padding: 15px;")
        header_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(header_label)
        
        # Create tabs
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        # Add tabs
        self.server_tab = ServerControlWidget(self.server_manager)
        self.model_tab = ModelManagementWidget(self.model_manager)
        self.training_tab = TrainingWidget(self.training_manager)
        self.monitor_tab = SystemMonitorWidget()
        self.dialer_tab = AdvancedAIDialerWidget()
        
        self.tabs.addTab(self.server_tab, "🌐 Server Control")
        self.tabs.addTab(self.model_tab, "🤖 AI Models")
        self.tabs.addTab(self.training_tab, "🎓 Model Training")
        self.tabs.addTab(self.monitor_tab, "📊 System Monitor")
        self.tabs.addTab(self.dialer_tab, "📞 AI Dialer")
        
        # Status bar
        self.statusBar().showMessage("Ready - Junaya Advanced AI Platform v2.0.0")
        
    def load_settings(self):
        """Load application settings"""
        geometry = self.settings.value("geometry")
        if geometry:
            self.restoreGeometry(geometry)
            
    def closeEvent(self, event):
        """Handle application close"""
        self.settings.setValue("geometry", self.saveGeometry())
        self.server_manager.stop_server()
        event.accept()

def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Set dark theme
    app.setStyleSheet("""
        QMainWindow {
            background-color: #2c3e50;
        }
        QTabWidget::pane {
            border: 1px solid #34495e;
            background-color: #ecf0f1;
        }
        QTabBar::tab {
            background-color: #34495e;
            color: white;
            padding: 8px 16px;
            margin-right: 2px;
        }
        QTabBar::tab:selected {
            background-color: #3498db;
        }
        QGroupBox {
            font-weight: bold;
            border: 2px solid #bdc3c7;
            border-radius: 5px;
            margin-top: 1ex;
            padding-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px 0 5px;
        }
        QPushButton {
            background-color: #3498db;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            font-weight: bold;
        }
        QPushButton:hover {
            background-color: #2980b9;
        }
        QPushButton:pressed {
            background-color: #21618c;
        }
        QTextEdit {
            border: 1px solid #bdc3c7;
            border-radius: 4px;
            padding: 4px;
            background-color: white;
        }
        QLineEdit {
            border: 1px solid #bdc3c7;
            border-radius: 4px;
            padding: 4px;
            background-color: white;
        }
        QComboBox {
            border: 1px solid #bdc3c7;
            border-radius: 4px;
            padding: 4px;
            background-color: white;
        }
        QProgressBar {
            border: 1px solid #bdc3c7;
            border-radius: 4px;
            text-align: center;
            background-color: #ecf0f1;
        }
        QProgressBar::chunk {
            background-color: #27ae60;
            border-radius: 3px;
        }
    """)
    
    # Create and show main window
    window = MainWindow()
    window.show()
    
    # Start application event loop
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()