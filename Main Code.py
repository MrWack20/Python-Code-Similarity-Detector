import re
import ast
from io import BytesIO
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score, precision_score, \
    recall_score, f1_score


# ============================================================
# PREPROCESSING
# ============================================================

def clean_code(code):
    if pd.isna(code):
        return ""
    code = str(code)
    code = re.sub(r'#.*', '', code)
    code = re.sub(r'(""".*?"""|\'\'\'.*?\'\'\')', '', code, flags=re.S)
    return code.strip()


def tokenize_code(code):
    try:
        import tokenize
        tokens = [tok.string for tok in tokenize.tokenize(BytesIO(code.encode("utf-8")).readline)]
        tokens = [t for t in tokens if t.strip() != ""]
        return tokens
    except:
        return code.split()


def extract_ast_structure(code):
    try:
        tree = ast.parse(code)
        return [type(node).__name__ for node in ast.walk(tree)]
    except:
        return []


# ============================================================
# CODEBERT LOADING
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"  # checks for GPU in system, if no GPU then use CPU
print(f"🚀 Using device: {device}")

tokenizer_cb = AutoTokenizer.from_pretrained("microsoft/codebert-base")
model_cb = AutoModel.from_pretrained("microsoft/codebert-base").to(device)  # Fetches Code_BERT online


def get_codebert_embedding(code):
    if not code.strip():
        return np.zeros(768)

    inputs = tokenizer_cb(code, return_tensors="pt",
                          truncation=True, padding=True,
                          max_length=512).to(device)

    with torch.no_grad():
        outputs = model_cb(**inputs)

    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()


# ============================================================
# SIMILARITY FUNCTIONS
# ============================================================

def cosine_similarity(a, b):
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def extract_features(code1, code2):
    c1 = clean_code(code1)
    c2 = clean_code(code2)

    emb1 = get_codebert_embedding(c1)
    emb2 = get_codebert_embedding(c2)

    sem_sim = cosine_similarity(emb1, emb2)

    ast1 = extract_ast_structure(c1)
    ast2 = extract_ast_structure(c2)

    ast1_set = set(ast1)
    ast2_set = set(ast2)

    ast_sim = len(ast1_set & ast2_set) / len(ast1_set | ast2_set) if len(ast1_set | ast2_set) else 0.0

    len_diff = abs(len(c1) - len(c2)) / max(len(c1), len(c2), 1)
    ast_len_diff = abs(len(ast1) - len(ast2)) / max(len(ast1), len(ast2), 1)

    return [sem_sim, ast_sim, len_diff, ast_len_diff]


# ============================================================
# UNIFIED APPLICATION WINDOW
# ============================================================

class CodeSimilarityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Code Similarity Checker & Trainer")
        self.root.geometry("1000x700")
        self.root.configure(bg="#f0f0f0")

        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Title.TLabel', font=('Arial', 16, 'bold'), background="#f0f0f0")
        style.configure('Subtitle.TLabel', font=('Arial', 11, 'bold'), background="#ffffff")
        style.configure('Info.TLabel', font=('Arial', 9), background="#ffffff")
        style.configure('TButton', font=('Arial', 10))
        style.configure('Action.TButton', font=('Arial', 10, 'bold'))

        # Create notebook for tabs
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)

        # Create frames for each tab
        self.training_frame = ttk.Frame(self.notebook)
        self.comparison_frame = ttk.Frame(self.notebook)

        self.notebook.add(self.training_frame, text='  Train Model  ')
        self.notebook.add(self.comparison_frame, text='  Compare Code  ')

        # Build UI for each tab
        self.build_training_ui()
        self.build_comparison_ui()

    # ============================================================
    # TRAINING TAB UI
    # ============================================================

    def build_training_ui(self):
        # Main container
        container = ttk.Frame(self.training_frame, padding="20")
        container.pack(fill='both', expand=True)

        # Title
        title_label = ttk.Label(container, text="Model Training", style='Title.TLabel')
        title_label.pack(pady=(0, 20))

        # Input section
        input_frame = ttk.LabelFrame(container, text="Dataset Configuration", padding="15")
        input_frame.pack(fill='x', pady=(0, 15))

        # CSV path
        csv_row = ttk.Frame(input_frame)
        csv_row.pack(fill='x', pady=5)

        ttk.Label(csv_row, text="Training CSV:", width=15).pack(side='left')
        self.csv_path = tk.StringVar()
        csv_entry = ttk.Entry(csv_row, textvariable=self.csv_path, font=('Arial', 9))
        csv_entry.pack(side='left', fill='x', expand=True, padx=(5, 5))

        ttk.Button(csv_row, text="Browse", command=self.browse_csv, width=10).pack(side='left', padx=(0, 5))
        ttk.Button(csv_row, text="Clear", command=lambda: self.csv_path.set(""), width=8).pack(side='left')

        # Info label
        info_label = ttk.Label(input_frame,
                               text="CSV must contain columns: code1, code2, similarity",
                               style='Info.TLabel',
                               foreground='#666')
        info_label.pack(fill='x', pady=(10, 0))

        # Action buttons
        btn_frame = ttk.Frame(container)
        btn_frame.pack(pady=15)

        self.train_btn = ttk.Button(btn_frame, text="▶ Start Training",
                                    command=self.start_training_thread,
                                    style='Action.TButton', width=20)
        self.train_btn.pack(side='left', padx=5)

        ttk.Button(btn_frame, text="Clear Output",
                   command=self.clear_training_output, width=15).pack(side='left', padx=5)

        # Output section
        output_frame = ttk.LabelFrame(container, text="Training Progress & Results", padding="10")
        output_frame.pack(fill='both', expand=True, pady=(0, 10))

        # Create text widget with scrollbar
        text_scroll_frame = ttk.Frame(output_frame)
        text_scroll_frame.pack(fill='both', expand=True)

        scrollbar = ttk.Scrollbar(text_scroll_frame)
        scrollbar.pack(side='right', fill='y')

        self.training_output = tk.Text(text_scroll_frame, height=15, width=70,
                                       font=('Consolas', 9), wrap='word',
                                       yscrollcommand=scrollbar.set,
                                       bg="#ffffff", relief='solid', borderwidth=1)
        self.training_output.pack(side='left', fill='both', expand=True)
        scrollbar.config(command=self.training_output.yview)

        # Configure text tags for colored output
        self.training_output.tag_config('success', foreground='#28a745', font=('Consolas', 9, 'bold'))
        self.training_output.tag_config('error', foreground='#dc3545', font=('Consolas', 9, 'bold'))
        self.training_output.tag_config('info', foreground='#007bff')
        self.training_output.tag_config('warning', foreground='#ffc107')
        self.training_output.tag_config('metric', foreground='#6f42c1', font=('Consolas', 9, 'bold'))

    def browse_csv(self):
        filename = filedialog.askopenfilename(
            title="Select Training Dataset",
            filetypes=[("CSV Files", ".csv"), ("All Files", ".*")]
        )
        if filename:
            self.csv_path.set(filename)

    def clear_training_output(self):
        self.training_output.delete('1.0', tk.END)

    def log_training(self, msg, tag='normal'):
        self.training_output.insert(tk.END, msg + "\n", tag)
        self.training_output.see(tk.END)
        self.root.update_idletasks()

    def start_training_thread(self):
        thread = threading.Thread(target=self.train_model, daemon=True)
        thread.start()

    def train_model(self):
        csv_file = self.csv_path.get()

        if not csv_file:
            messagebox.showerror("Error", "Please select a CSV dataset.")
            return

        self.train_btn.config(state='disabled')
        self.clear_training_output()

        try:
            self.log_training("=" * 60, 'info')
            self.log_training("📄 Loading dataset...", 'info')
            df = pd.read_csv(csv_file)
            self.log_training(f"✓ Loaded {len(df)} rows", 'success')

            # ==========================================
            # PRINT DATASET IN TERMINAL
            # ==========================================
            print("\n========= DATASET PREVIEW (first 5 rows) =========")
            print(df.head())

            print("\n========= FULL DATASET (all rows) =========")
            print(df.to_string())
            print("============================================\n")
            # ==========================================

            if not all(col in df.columns for col in ["code1", "code2", "similarity"]):
                messagebox.showerror("Error", "CSV must contain code1, code2, similarity columns.")
                return

            self.log_training("=" * 60, 'info')
            self.log_training("🔧 Extracting features (this may take a while)...", 'info')

            X = []
            y = []

            self.log_training("\n" + "=" * 60, 'info')
            self.log_training("📊 DETAILED FEATURE EXTRACTION RESULTS", 'metric')
            self.log_training("=" * 60, 'info')

            for idx, row in df.iterrows():
                self.log_training(f"\n➤ Row {idx + 1}/{len(df)}:", 'info')

                features = extract_features(row["code1"], row["code2"])
                X.append(features)
                y.append(row["similarity"])

                # Display individual metrics for this row
                self.log_training(f"  Cosine Similarity (Semantic):  {features[0]:.4f} ({features[0] * 100:.2f}%)",
                                  'metric')
                self.log_training(f"  AST Structure Similarity:      {features[1]:.4f} ({features[1] * 100:.2f}%)",
                                  'metric')
                self.log_training(f"  Code Length Difference:        {features[2]:.4f} ({features[2] * 100:.2f}%)",
                                  'metric')
                self.log_training(f"  AST Length Difference:         {features[3]:.4f} ({features[3] * 100:.2f}%)",
                                  'metric')
                self.log_training(
                    f"  Ground Truth Similarity:       {row['similarity']:.4f} ({row['similarity'] * 100:.2f}%)",
                    'warning')
                self.log_training("  " + "-" * 56, 'normal')

            X = np.array(X)
            y = np.array(y)

            self.log_training("\n" + "=" * 60, 'info')
            self.log_training(f"✓ Feature extraction complete!", 'success')
            self.log_training("=" * 60, 'info')
            self.log_training("🎯 Training RandomForest model...", 'info')

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            # Regression metrics
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)

            # Classification metrics (convert to binary: >0.5 = similar, <=0.5 = not similar)
            y_test_binary = (y_test > 0.5).astype(int)
            y_pred_binary = (y_pred > 0.5).astype(int)

            accuracy = accuracy_score(y_test_binary, y_pred_binary)
            precision = precision_score(y_test_binary, y_pred_binary, zero_division=0)
            recall = recall_score(y_test_binary, y_pred_binary, zero_division=0)
            f1 = f1_score(y_test_binary, y_pred_binary, zero_division=0)

            self.log_training("=" * 60, 'info')
            self.log_training("📊 MODEL PERFORMANCE METRICS", 'metric')
            self.log_training("=" * 60, 'info')
            self.log_training("", 'normal')
            self.log_training("REGRESSION METRICS:", 'info')
            self.log_training(f"  Mean Squared Error (MSE):    {mse:.6f}", 'metric')
            self.log_training(f"  R² Score:                    {r2:.6f}", 'metric')
            self.log_training(f"  Mean Absolute Error (MAE):   {mae:.6f}", 'metric')
            self.log_training("", 'normal')
            self.log_training("CLASSIFICATION METRICS (threshold = 0.5):", 'info')
            self.log_training(f"  Accuracy:                    {accuracy:.6f} ({accuracy * 100:.2f}%)", 'metric')
            self.log_training(f"  Precision:                   {precision:.6f} ({precision * 100:.2f}%)", 'metric')
            self.log_training(f"  Recall:                      {recall:.6f} ({recall * 100:.2f}%)", 'metric')
            self.log_training(f"  F1-Score:                    {f1:.6f}", 'metric')
            self.log_training("", 'normal')
            self.log_training("=" * 60, 'info')

            joblib.dump(model, "code_similarity_model.pkl")
            self.log_training("💾 Model saved as 'code_similarity_model.pkl'", 'success')
            self.log_training("✅ TRAINING COMPLETE!", 'success')
            self.log_training("=" * 60, 'info')

            messagebox.showinfo("Success", "Model training completed successfully!")

        except Exception as e:
            self.log_training(f"❌ ERROR: {str(e)}", 'error')
            messagebox.showerror("Training Error", f"An error occurred:\n{str(e)}")

        finally:
            self.train_btn.config(state='normal')

    # ============================================================
    # COMPARISON TAB UI
    # ============================================================

    def build_comparison_ui(self):
        # Main container
        container = ttk.Frame(self.comparison_frame, padding="20")
        container.pack(fill='both', expand=True)

        # Title
        title_label = ttk.Label(container, text="Code Comparison", style='Title.TLabel')
        title_label.pack(pady=(0, 20))

        # Input section
        input_frame = ttk.LabelFrame(container, text="File Selection", padding="15")
        input_frame.pack(fill='x', pady=(0, 15))

        # File 1
        file1_row = ttk.Frame(input_frame)
        file1_row.pack(fill='x', pady=5)

        ttk.Label(file1_row, text="Python File 1:", width=15).pack(side='left')
        self.file1_path = tk.StringVar()
        file1_entry = ttk.Entry(file1_row, textvariable=self.file1_path, font=('Arial', 9))
        file1_entry.pack(side='left', fill='x', expand=True, padx=(5, 5))

        ttk.Button(file1_row, text="Browse", command=self.browse_file1, width=10).pack(side='left', padx=(0, 5))
        ttk.Button(file1_row, text="Clear", command=lambda: self.file1_path.set(""), width=8).pack(side='left')

        # File 2
        file2_row = ttk.Frame(input_frame)
        file2_row.pack(fill='x', pady=5)

        ttk.Label(file2_row, text="Python File 2:", width=15).pack(side='left')
        self.file2_path = tk.StringVar()
        file2_entry = ttk.Entry(file2_row, textvariable=self.file2_path, font=('Arial', 9))
        file2_entry.pack(side='left', fill='x', expand=True, padx=(5, 5))

        ttk.Button(file2_row, text="Browse", command=self.browse_file2, width=10).pack(side='left', padx=(0, 5))
        ttk.Button(file2_row, text="Clear", command=lambda: self.file2_path.set(""), width=8).pack(side='left')

        # Action buttons
        btn_frame = ttk.Frame(container)
        btn_frame.pack(pady=15)

        self.compare_btn = ttk.Button(btn_frame, text="🔍 Compare Files",
                                      command=self.compare_files,
                                      style='Action.TButton', width=20)
        self.compare_btn.pack(side='left', padx=5)

        ttk.Button(btn_frame, text="Clear Results",
                   command=self.clear_comparison_output, width=15).pack(side='left', padx=5)

        # Results section
        results_frame = ttk.LabelFrame(container, text="Comparison Results", padding="10")
        results_frame.pack(fill='both', expand=True, pady=(0, 10))

        # Create text widget with scrollbar
        text_scroll_frame = ttk.Frame(results_frame)
        text_scroll_frame.pack(fill='both', expand=True)

        scrollbar = ttk.Scrollbar(text_scroll_frame)
        scrollbar.pack(side='right', fill='y')

        self.comparison_output = tk.Text(text_scroll_frame, height=15, width=70,
                                         font=('Consolas', 10), wrap='word',
                                         yscrollcommand=scrollbar.set,
                                         bg="#ffffff", relief='solid', borderwidth=1)
        self.comparison_output.pack(side='left', fill='both', expand=True)
        scrollbar.config(command=self.comparison_output.yview)

        # Configure text tags for colored output
        self.comparison_output.tag_config('header', foreground='#007bff', font=('Consolas', 11, 'bold'))
        self.comparison_output.tag_config('metric', foreground='#6f42c1', font=('Consolas', 10))
        self.comparison_output.tag_config('score', foreground='#000000', font=('Consolas', 14, 'bold'))
        self.comparison_output.tag_config('high', foreground='#dc3545', font=('Consolas', 11, 'bold'))
        self.comparison_output.tag_config('moderate', foreground='#ffc107', font=('Consolas', 11, 'bold'))
        self.comparison_output.tag_config('low', foreground='#28a745', font=('Consolas', 11, 'bold'))
        self.comparison_output.tag_config('separator', foreground='#6c757d')

    def browse_file1(self):
        filename = filedialog.askopenfilename(
            title="Select First Python File",
            filetypes=[("Python Files", ".py"), ("All Files", ".*")]
        )
        if filename:
            self.file1_path.set(filename)

    def browse_file2(self):
        filename = filedialog.askopenfilename(
            title="Select Second Python File",
            filetypes=[("Python Files", ".py"), ("All Files", ".*")]
        )
        if filename:
            self.file2_path.set(filename)

    def clear_comparison_output(self):
        self.comparison_output.delete('1.0', tk.END)

    def log_comparison(self, msg, tag='normal'):
        self.comparison_output.insert(tk.END, msg, tag)
        self.root.update_idletasks()

    def compare_files(self):
        try:
            model = joblib.load("code_similarity_model.pkl")
        except:
            messagebox.showerror("Error", "Trained model not found. Please train the model first!")
            return

        file1 = self.file1_path.get()
        file2 = self.file2_path.get()

        if not file1 or not file2:
            messagebox.showerror("Error", "Please select two Python files.")
            return

        self.compare_btn.config(state='disabled')
        self.clear_comparison_output()

        try:
            with open(file1, "r", errors="ignore") as f:
                code1 = f.read()

            with open(file2, "r", errors="ignore") as f:
                code2 = f.read()

            features = extract_features(code1, code2)
            pred = float(np.clip(model.predict([features])[0], 0, 1))
            pred_percentage = pred * 100

            # Display results with formatting
            self.log_comparison("╔" + "═" * 58 + "╗\n", 'separator')
            self.log_comparison("║" + " " * 15 + "SIMILARITY ANALYSIS" + " " * 24 + "║\n", 'header')
            self.log_comparison("╠" + "═" * 58 + "╣\n", 'separator')

            self.log_comparison("║ Semantic Similarity:      ", 'metric')
            self.log_comparison(f"{features[0]:.3f} ({features[0] * 100:.1f}%)" + " " * (
                    21 - len(f"{features[0]:.3f} ({features[0] * 100:.1f}%)")) + "║\n", 'metric')

            self.log_comparison("║ AST Structure Similarity:  ", 'metric')
            self.log_comparison(f"{features[1]:.3f} ({features[1] * 100:.1f}%)" + " " * (
                    21 - len(f"{features[1]:.3f} ({features[1] * 100:.1f}%)")) + "║\n", 'metric')

            self.log_comparison("║ Code Length Difference:    ", 'metric')
            self.log_comparison(f"{features[2]:.3f} ({features[2] * 100:.1f}%)" + " " * (
                    21 - len(f"{features[2]:.3f} ({features[2] * 100:.1f}%)")) + "║\n", 'metric')

            self.log_comparison("║ AST Length Difference:     ", 'metric')
            self.log_comparison(f"{features[3]:.3f} ({features[3] * 100:.1f}%)" + " " * (
                    21 - len(f"{features[3]:.3f} ({features[3] * 100:.1f}%)")) + "║\n", 'metric')

            self.log_comparison("╠" + "═" * 58 + "╣\n", 'separator')

            self.log_comparison("║" + " " * 58 + "║\n", 'separator')
            self.log_comparison("║  FINAL SIMILARITY SCORE:   ", 'score')
            score_str = f"{pred:.3f} (Score: 0-1 scale)"
            self.log_comparison(score_str + " " * (30 - len(score_str)) + "║\n", 'score')
            self.log_comparison("║  SIMILARITY PERCENTAGE:    ", 'score')
            percent_str = f"{pred_percentage:.2f}%"
            self.log_comparison(percent_str + " " * (30 - len(percent_str)) + "║\n", 'score')
            self.log_comparison("║" + " " * 58 + "║\n", 'separator')

            self.log_comparison("╠" + "═" * 58 + "╣\n", 'separator')

            # Verdict
            if pred > 0.8:
                self.log_comparison("║  ⚠️  HIGH SIMILARITY DETECTED" + " " * 26 + "║\n", 'high')
                self.log_comparison("║      Possible plagiarism - requires review" + " " * 10 + "║\n", 'high')
            elif pred > 0.6:
                self.log_comparison("║  ⚡ MODERATE SIMILARITY" + " " * 31 + "║\n", 'moderate')
                self.log_comparison("║      Manual review recommended" + " " * 22 + "║\n", 'moderate')
            else:
                self.log_comparison("║  ✓  LOW SIMILARITY" + " " * 36 + "║\n", 'low')
                self.log_comparison("║      Codes are significantly different" + " " * 14 + "║\n", 'low')

            self.log_comparison("╚" + "═" * 58 + "╝\n", 'separator')

        except Exception as e:
            messagebox.showerror("Comparison Error", f"An error occurred:\n{str(e)}")

        finally:
            self.compare_btn.config(state='normal')


# ============================================================
# MAIN APP LAUNCH
# ============================================================

if __name__ == "_main_":
    root = tk.Tk()
    app = CodeSimilarityApp(root)
    root.mainloop()
