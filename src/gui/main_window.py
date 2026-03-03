# src/gui/main_window.py
"""
PROFESSIONAL DSP STUDIO MAIN INTERFACE
PyQt6 implementation with real-time plotting
"""

import sys 
import numpy as np 
from PyQt6.QtWidgets import ( QApplication, QWidget, QPushButton, QVBoxLayout, QLabel, QGridLayout, 
                             QTabWidget, QMessageBox, QComboBox, QSpinBox, QDoubleSpinBox, QHBoxLayout, 
                             QGroupBox, QCheckBox, QTextEdit, QFileDialog, QMainWindow, QDockWidget, QListWidget ) 
from PyQt6.QtCore import Qt, pyqtSignal 
from PyQt6.QtGui import QFont, QAction
import pyqtgraph as pg
import qtawesome as qta
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import threading

from core.dsp_engine import DSPEngine, FilterInstance, FilterSpecs, FilterFamily
from core.fixed_point import FixedPointSimulator, FixedPointConfig, QFormat

class MplCanvas(FigureCanvasQTAgg):
    """Matplotlib canvas for high-quality plots"""
    
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super(MplCanvas, self).__init__(self.fig)

class FilterDesignPanel(QWidget):
    """Filter configuration panel"""
    
    filter_designed = pyqtSignal(object)  # FilterInstance
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        layout = QGridLayout()
        
        # Filter Family
        layout.addWidget(QLabel("Filter Family:"), 0, 0)
        self.family_combo = QComboBox()
        self.family_combo.addItems([f.value for f in FilterFamily])
        self.family_combo.currentTextChanged.connect(self.on_family_changed)
        layout.addWidget(self.family_combo, 0, 1)
        
        # Filter Type
        layout.addWidget(QLabel("Filter Type:"), 1, 0)
        self.type_combo = QComboBox()
        self.type_combo.addItems(['lowpass', 'highpass', 'bandpass', 'bandstop'])
        layout.addWidget(self.type_combo, 1, 1)
        
        # Order
        layout.addWidget(QLabel("Order:"), 2, 0)
        self.order_spin = QSpinBox()
        self.order_spin.setRange(1, 100)
        self.order_spin.setValue(8)
        layout.addWidget(self.order_spin, 2, 1)
        
        # Sampling Frequency
        layout.addWidget(QLabel("Fs (Hz):"), 3, 0)
        self.fs_spin = QDoubleSpinBox()
        self.fs_spin.setRange(1, 1e6)
        self.fs_spin.setValue(48000)
        self.fs_spin.setSuffix(" Hz")
        layout.addWidget(self.fs_spin, 3, 1)
        
        # Cutoff Frequency(ies)
        layout.addWidget(QLabel("Fc (Hz):"), 4, 0)
        self.fc_layout = QHBoxLayout()
        self.fc1_spin = QDoubleSpinBox()
        self.fc1_spin.setRange(1, 1e6)
        self.fc1_spin.setValue(1000)
        self.fc1_spin.setSuffix(" Hz")
        self.fc_layout.addWidget(self.fc1_spin)
        
        self.fc2_spin = QDoubleSpinBox()
        self.fc2_spin.setRange(1, 1e6)
        self.fc2_spin.setValue(2000)
        self.fc2_spin.setSuffix(" Hz")
        self.fc2_spin.setVisible(False)
        self.fc_layout.addWidget(self.fc2_spin)
        layout.addLayout(self.fc_layout, 4, 1)
        
        # Ripple (dB)
        layout.addWidget(QLabel("Ripple (dB):"), 5, 0)
        self.ripple_spin = QDoubleSpinBox()
        self.ripple_spin.setRange(0.01, 10)
        self.ripple_spin.setValue(0.1)
        self.ripple_spin.setSuffix(" dB")
        layout.addWidget(self.ripple_spin, 5, 1)
        
        # Stopband Attenuation
        layout.addWidget(QLabel("Stopband (dB):"), 6, 0)
        self.stopband_spin = QDoubleSpinBox()
        self.stopband_spin.setRange(10, 120)
        self.stopband_spin.setValue(60)
        self.stopband_spin.setSuffix(" dB")
        layout.addWidget(self.stopband_spin, 6, 1)
        
        # Design Button
        self.design_btn = QPushButton("Design Filter")
        self.design_btn.setIcon(qta.icon('fa5s.cogs'))
        self.design_btn.clicked.connect(self.design_filter)
        layout.addWidget(self.design_btn, 7, 0, 1, 2)
        
        # Fixed-Point Settings
        fixed_group = QGroupBox("Fixed-Point Simulation")
        fixed_layout = QGridLayout()
        
        fixed_layout.addWidget(QLabel("Format:"), 0, 0)
        self.fixed_combo = QComboBox()
        self.fixed_combo.addItems(['Q7', 'Q15', 'Q31', 'Float32', 'Float64'])
        fixed_layout.addWidget(self.fixed_combo, 0, 1)
        
        self.saturate_check = QCheckBox("Saturation")
        self.saturate_check.setChecked(True)
        fixed_layout.addWidget(self.saturate_check, 1, 0, 1, 2)
        
        fixed_group.setLayout(fixed_layout)
        layout.addWidget(fixed_group, 8, 0, 1, 2)
        
        self.setLayout(layout)
        
        # Connect type change to update UI
        self.type_combo.currentTextChanged.connect(self.on_type_changed)
        
    def on_type_changed(self, filter_type):
        """Update UI based on filter type"""
        self.fc2_spin.setVisible(filter_type in ['bandpass', 'bandstop'])
        
    def on_family_changed(self, family):
        """Update available options based on filter family"""
        # Enable/disable parameters based on family
        is_iir = family in [FilterFamily.BUTTERWORTH.value,
                           FilterFamily.CHEBYSHEV_I.value,
                           FilterFamily.CHEBYSHEV_II.value,
                           FilterFamily.ELLIPTIC.value,
                           FilterFamily.BESSEL.value]
        
        self.ripple_spin.setEnabled(is_iir)
        self.stopband_spin.setEnabled(is_iir)
        
    def design_filter(self):
        """Create filter based on current settings"""
        # Map family string to enum
        family_map = {f.value: f for f in FilterFamily}
        family = family_map[self.family_combo.currentText()]
        
        # Get cutoff frequencies
        fc = [self.fc1_spin.value()]
        if self.type_combo.currentText() in ['bandpass', 'bandstop']:
            fc.append(self.fc2_spin.value())
            
        specs = FilterSpecs(
            family=family,
            filter_type=self.type_combo.currentText(),
            order=self.order_spin.value(),
            fs=self.fs_spin.value(),
            fc=fc,
            ripple=self.ripple_spin.value(),
            stopband_atten=self.stopband_spin.value()
        )
        
        # Create and design filter
        filter_name = f"{family.value}_{len(fc)}Hz"
        filter_instance = FilterInstance(filter_name, specs)
        filter_instance.design()
        
        self.filter_designed.emit(filter_instance)

class PlotPanel(QWidget):
    """Multi-view plotting panel"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout()
        
        # Tab widget for different plot types
        self.tabs = QTabWidget()
        
        # Magnitude Response
        self.mag_canvas = MplCanvas(self, width=8, height=4)
        self.tabs.addTab(self.mag_canvas, "Magnitude (dB)")
        
        # Phase Response
        self.phase_canvas = MplCanvas(self, width=8, height=4)
        self.tabs.addTab(self.phase_canvas, "Phase")
        
        # Pole-Zero
        self.pz_canvas = MplCanvas(self, width=5, height=5)
        self.tabs.addTab(self.pz_canvas, "Pole-Zero")
        
        # Impulse Response
        self.impulse_canvas = MplCanvas(self, width=8, height=4)
        self.tabs.addTab(self.impulse_canvas, "Impulse")
        
        # Step Response
        self.step_canvas = MplCanvas(self, width=8, height=4)
        self.tabs.addTab(self.step_canvas, "Step")
        
        # Group Delay
        self.gd_canvas = MplCanvas(self, width=8, height=4)
        self.tabs.addTab(self.gd_canvas, "Group Delay")
        
        layout.addWidget(self.tabs)
        self.setLayout(layout)
        
    def update_plots(self, filter_instance: FilterInstance):
        """Update all plots with new filter data"""
        analysis = filter_instance.analyze()
        
        # Magnitude plot
        self.mag_canvas.fig.clear()
        ax = self.mag_canvas.fig.add_subplot(111)
        ax.semilogx(analysis['frequencies'], analysis['magnitude_db'])
        ax.grid(True, which='both', alpha=0.3)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Magnitude (dB)')
        ax.set_title(f'Magnitude Response - {filter_instance.name}')
        self.mag_canvas.draw()
        
        # Phase plot
        self.phase_canvas.fig.clear()
        ax = self.phase_canvas.fig.add_subplot(111)
        ax.semilogx(analysis['frequencies'], np.rad2deg(analysis['phase']))
        ax.grid(True, which='both', alpha=0.3)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Phase (degrees)')
        ax.set_title('Phase Response')
        self.phase_canvas.draw()
        
        # Pole-Zero plot
        self.pz_canvas.fig.clear()
        ax = self.pz_canvas.fig.add_subplot(111)
        
        # Plot unit circle
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.5)
        
        # Plot zeros and poles
        ax.plot(np.real(analysis['zeros']), np.imag(analysis['zeros']), 
                'bo', markersize=8, label='Zeros')
        ax.plot(np.real(analysis['poles']), np.imag(analysis['poles']), 
                'rx', markersize=10, label='Poles')
        
        ax.axis('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Real')
        ax.set_ylabel('Imaginary')
        ax.set_title(f'Pole-Zero Plot (Stability: {analysis["stability"]})')
        ax.legend()
        self.pz_canvas.draw()
        
        # Update status bar with stability info
        return analysis

class CodeGenerationPanel(QWidget):
    """Code generation and export panel"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout()
        
        # Language selection
        lang_layout = QHBoxLayout()
        lang_layout.addWidget(QLabel("Language:"))
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(['C (CMSIS-DSP)', 'C (Standard)', 'Python', 'MATLAB'])
        lang_layout.addWidget(self.lang_combo)
        layout.addLayout(lang_layout)
        
        # Format options
        self.float_check = QCheckBox("Use floats")
        self.float_check.setChecked(True)
        layout.addWidget(self.float_check)
        
        self.sos_check = QCheckBox("Second-Order Sections")
        self.sos_check.setChecked(True)
        layout.addWidget(self.sos_check)
        
        # Generate button
        self.generate_btn = QPushButton("Generate Code")
        self.generate_btn.setIcon(qta.icon('fa5s.code'))
        self.generate_btn.clicked.connect(self.generate_code)
        layout.addWidget(self.generate_btn)
        
        # Code display
        self.code_text = QTextEdit()
        self.code_text.setFont(QFont("Courier New", 10))
        self.code_text.setReadOnly(True)
        layout.addWidget(self.code_text)
        
        # Export buttons
        btn_layout = QHBoxLayout()
        self.copy_btn = QPushButton("Copy to Clipboard")
        self.copy_btn.clicked.connect(self.copy_to_clipboard)
        btn_layout.addWidget(self.copy_btn)
        
        self.save_btn = QPushButton("Save to File")
        self.save_btn.clicked.connect(self.save_to_file)
        btn_layout.addWidget(self.save_btn)
        layout.addLayout(btn_layout)
        
        self.setLayout(layout)
        
        self.current_filter = None
        
    def set_filter(self, filter_instance):
        self.current_filter = filter_instance
        
    def generate_code(self):
        """Generate code for current filter"""
        if not self.current_filter:
            self.code_text.setText("// No filter designed yet")
            return
            
        lang = self.lang_combo.currentText()
        
        if lang == 'C (CMSIS-DSP)':
            code = self.generate_cmsis_c()
        elif lang == 'C (Standard)':
            code = self.generate_standard_c()
        elif lang == 'Python':
            code = self.generate_python()
        else:  # MATLAB
            code = self.generate_matlab()
            
        self.code_text.setText(code)
        
    def generate_cmsis_c(self):
        """Generate CMSIS-DSP compatible C code"""
        f = self.current_filter
        
        if f.sos is not None:
            # IIR - Biquad cascade
            num_stages = len(f.sos)
            coeffs = []
            for stage in f.sos:
                coeffs.extend([stage[0], stage[1], stage[2], stage[3], stage[4]])
                
            code = f"""/*
 * CMSIS-DSP Biquad Cascade IIR Filter
 * Generated by DSP Studio
 * Filter: {f.name}
 * Order: {f.specs.order}
 * Sampling Rate: {f.specs.fs} Hz
 */

#include "arm_math.h"

#define NUM_STAGES {num_stages}

/* Filter coefficients (arranged as [b0, b1, b2, a1, a2] per stage) */
const float32_t {f.name}_coeffs[{len(coeffs)}] = {{
    {', '.join([f'{c:.8f}f' for c in coeffs])}
}};

/* Filter state buffer (4 * NUM_STAGES) */
float32_t {f.name}_state[4 * NUM_STAGES];

/* Filter instance */
arm_biquad_casd_df1_inst_f32 {f.name}_inst;

/* Initialization function */
void {f.name}_init(void) {{
    arm_biquad_cascade_df1_init_f32(&{f.name}_inst, NUM_STAGES,
                                    (float32_t *)&{f.name}_coeffs[0],
                                    &{f.name}_state[0]);
}}

/* Processing function */
void {f.name}_process(float32_t *pSrc, float32_t *pDst, uint32_t blockSize) {{
    arm_biquad_cascade_df1_f32(&{f.name}_inst, pSrc, pDst, blockSize);
}}
"""
        else:
            # FIR
            coeffs = f.coeffs
            
            code = f"""/*
 * CMSIS-DSP FIR Filter
 * Generated by DSP Studio
 * Filter: {f.name}
 * Order: {f.specs.order}
 * Sampling Rate: {f.specs.fs} Hz
 */

#include "arm_math.h"

#define FIR_NUM_TAPS {len(coeffs)}
#define FIR_BLOCK_SIZE 32

/* Filter coefficients */
const float32_t {f.name}_coeffs[FIR_NUM_TAPS] = {{
    {', '.join([f'{c:.8f}f' for c in coeffs])}
}};

/* Filter state buffer (num_taps + block_size - 1) */
float32_t {f.name}_state[FIR_NUM_TAPS + FIR_BLOCK_SIZE - 1];

/* Filter instance */
arm_fir_instance_f32 {f.name}_inst;

/* Initialization function */
void {f.name}_init(void) {{
    arm_fir_init_f32(&{f.name}_inst, FIR_NUM_TAPS,
                     (float32_t *)&{f.name}_coeffs[0],
                     &{f.name}_state[0], FIR_BLOCK_SIZE);
}}

/* Processing function */
void {f.name}_process(float32_t *pSrc, float32_t *pDst, uint32_t blockSize) {{
    arm_fir_f32(&{f.name}_inst, pSrc, pDst, blockSize);
}}
"""
        return code
    
    def copy_to_clipboard(self):
        """Copy code to clipboard"""
        clipboard = QApplication.clipboard()
        clipboard.setText(self.code_text.toPlainText())
        QMessageBox.information(self, "Success", "Code copied to clipboard!")
        
    def save_to_file(self):
        """Save code to file"""
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Code", "", 
            "C Files (*.c *.h);;Python Files (*.py);;All Files (*.*)"
        )
        if filename:
            with open(filename, 'w') as f:
                f.write(self.code_text.toPlainText())
            QMessageBox.information(self, "Success", f"Code saved to {filename}")

class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.dsp_engine = DSPEngine()
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle("DSP Studio - Professional Filter Design")
        self.setGeometry(100, 100, 1400, 900)
        
        # Set application style
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2b2b2b;
            }
            QDockWidget {
                color: #ffffff;
                font-weight: bold;
            }
            QTabWidget::pane {
                border: 1px solid #444;
            }
        """)
        
        # Create central widget with plots
        self.plot_panel = PlotPanel()
        self.setCentralWidget(self.plot_panel)
        
        # Create dockable panels
        self.create_filter_dock()
        self.create_code_dock()
        self.create_chain_dock()
        self.create_info_dock()
        
        # Create menu bar
        self.create_menus()
        
        # Create status bar
        self.statusBar().showMessage("Ready")
        
    def create_filter_dock(self):
        """Create filter design dock"""
        dock = QDockWidget("Filter Design", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | 
                            Qt.DockWidgetArea.RightDockWidgetArea)
        
        self.filter_panel = FilterDesignPanel()
        self.filter_panel.filter_designed.connect(self.on_filter_designed)
        dock.setWidget(self.filter_panel)
        
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        
    def create_code_dock(self):
        """Create code generation dock"""
        dock = QDockWidget("Code Generation", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea |
                            Qt.DockWidgetArea.BottomDockWidgetArea)
        
        self.code_panel = CodeGenerationPanel()
        dock.setWidget(self.code_panel)
        
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        
    def create_chain_dock(self):
        """Create DSP chain builder dock"""
        dock = QDockWidget("DSP Chain Builder", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        
        chain_widget = QWidget()
        layout = QVBoxLayout()
        
        # List of available filters
        self.filter_list = QListWidget()
        self.filter_list.setMaximumHeight(100)
        layout.addWidget(QLabel("Available Filters:"))
        layout.addWidget(self.filter_list)
        
        # Chain order
        self.chain_list = QListWidget()
        layout.addWidget(QLabel("Processing Chain:"))
        layout.addWidget(self.chain_list)
        
        # Buttons
        btn_layout = QHBoxLayout()
        add_btn = QPushButton("Add →")
        add_btn.clicked.connect(self.add_to_chain)
        btn_layout.addWidget(add_btn)
        
        remove_btn = QPushButton("← Remove")
        remove_btn.clicked.connect(self.remove_from_chain)
        btn_layout.addWidget(remove_btn)
        
        up_btn = QPushButton("↑")
        up_btn.clicked.connect(self.move_up)
        btn_layout.addWidget(up_btn)
        
        down_btn = QPushButton("↓")
        down_btn.clicked.connect(self.move_down)
        btn_layout.addWidget(down_btn)
        layout.addLayout(btn_layout)
        
        chain_widget.setLayout(layout)
        dock.setWidget(chain_widget)
        
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        
    def create_info_dock(self):
        """Create filter information dock"""
        dock = QDockWidget("Filter Information", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea |
                            Qt.DockWidgetArea.BottomDockWidgetArea)
        
        info_widget = QWidget()
        layout = QVBoxLayout()
        
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMaximumHeight(200)
        layout.addWidget(self.info_text)
        
        info_widget.setLayout(layout)
        dock.setWidget(info_widget)
        
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        
    def create_menus(self):
        """Create application menus"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        new_action = QAction("&New Project", self)
        new_action.setShortcut("Ctrl+N")
        new_action.triggered.connect(self.new_project)
        file_menu.addAction(new_action)
        
        open_action = QAction("&Open Project...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_project)
        file_menu.addAction(open_action)
        
        save_action = QAction("&Save Project", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_project)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        export_action = QAction("&Export Report (PDF)...", self)
        export_action.triggered.connect(self.export_report)
        file_menu.addAction(export_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Tools menu
        tools_menu = menubar.addMenu("&Tools")
        
        monte_carlo_action = QAction("Monte Carlo Analysis...", self)
        monte_carlo_action.triggered.connect(self.monte_carlo_analysis)
        tools_menu.addAction(monte_carlo_action)
        
        sensitivity_action = QAction("Coefficient Sensitivity...", self)
        sensitivity_action.triggered.connect(self.sensitivity_analysis)
        tools_menu.addAction(sensitivity_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        dark_action = QAction("Dark Theme", self)
        dark_action.setCheckable(True)
        dark_action.setChecked(True)
        dark_action.triggered.connect(self.toggle_theme)
        view_menu.addAction(dark_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        docs_action = QAction("Documentation", self)
        docs_action.triggered.connect(self.show_docs)
        help_menu.addAction(docs_action)
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
    def on_filter_designed(self, filter_instance):
        """Handle newly designed filter"""
        self.dsp_engine.add_filter(filter_instance)
        self.code_panel.set_filter(filter_instance)
        
        # Add to filter list
        self.filter_list.addItem(filter_instance.name)
        
        # Update plots
        analysis = self.plot_panel.update_plots(filter_instance)
        
        # Update info panel
        info = f"""
Filter: {filter_instance.name}
Type: {filter_instance.specs.filter_type}
Order: {filter_instance.specs.order}
Fs: {filter_instance.specs.fs} Hz
Fc: {filter_instance.specs.fc} Hz

Stability: {'✓ Stable' if analysis['stability'] else '⚠ UNSTABLE'}
Stability Margin: {analysis['stability_margin']:.6f}
Group Delay: {filter_instance.group_delay:.2f} samples
        """
        self.info_text.setText(info)
        
        # Update status
        self.statusBar().showMessage(f"Filter designed: {filter_instance.name}", 3000)
        
    def add_to_chain(self):
        """Add selected filter to processing chain"""
        current = self.filter_list.currentItem()
        if current:
            self.chain_list.addItem(current.text())
            self.dsp_engine.set_chain(
                [self.chain_list.item(i).text() 
                 for i in range(self.chain_list.count())]
            )
            
    def remove_from_chain(self):
        """Remove selected filter from chain"""
        current = self.chain_list.currentItem()
        if current:
            self.chain_list.takeItem(self.chain_list.row(current))
            self.dsp_engine.set_chain(
                [self.chain_list.item(i).text() 
                 for i in range(self.chain_list.count())]
            )
            
    def move_up(self):
        """Move filter up in chain"""
        current = self.chain_list.currentRow()
        if current > 0:
            item = self.chain_list.takeItem(current)
            self.chain_list.insertItem(current - 1, item)
            self.chain_list.setCurrentRow(current - 1)
            
    def move_down(self):
        """Move filter down in chain"""
        current = self.chain_list.currentRow()
        if current < self.chain_list.count() - 1:
            item = self.chain_list.takeItem(current)
            self.chain_list.insertItem(current + 1, item)
            self.chain_list.setCurrentRow(current + 1)
            
    def new_project(self):
        """Start new project"""
        self.filter_list.clear()
        self.chain_list.clear()
        self.dsp_engine = DSPEngine()
        self.statusBar().showMessage("New project created")
        
    def open_project(self):
        """Open existing project"""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "", "DSP Studio Files (*.dfstudio)"
        )
        if filename:
            # Load project (implement project manager)
            self.statusBar().showMessage(f"Loaded project: {filename}")
            
    def save_project(self):
        """Save current project"""
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Project", "", "DSP Studio Files (*.dfstudio)"
        )
        if filename:
            # Save project (implement project manager)
            self.statusBar().showMessage(f"Saved project: {filename}")
            
    def export_report(self):
        """Export PDF report"""
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export Report", "", "PDF Files (*.pdf)"
        )
        if filename:
            # Generate PDF report
            self.statusBar().showMessage(f"Report exported: {filename}")
            
    def monte_carlo_analysis(self):
        """Run Monte Carlo tolerance analysis"""
        # Implement Monte Carlo simulation
        QMessageBox.information(self, "Monte Carlo", 
                               "Monte Carlo analysis will be implemented here")
                               
    def sensitivity_analysis(self):
        """Run coefficient sensitivity analysis"""
        # Implement sensitivity analysis
        QMessageBox.information(self, "Sensitivity", 
                               "Sensitivity analysis will be implemented here")
                               
    def toggle_theme(self, checked):
        """Toggle between dark and light theme"""
        if checked:
            self.setStyleSheet("""
                QMainWindow {
                    background-color: #2b2b2b;
                }
                QDockWidget {
                    color: #ffffff;
                }
            """)
        else:
            self.setStyleSheet("")
            
    def show_docs(self):
        """Show documentation"""
        QMessageBox.information(self, "Documentation",
                               "Documentation will be available in the final release")
                               
    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(self, "About DSP Studio",
                         "DSP Studio v1.0\n"
                         "Professional Digital Filter Design Tool\n"
                         "For STM32/CMSIS-DSP and Embedded Systems")