import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

# Configurar estilo dos gráficos
sns.set(style="whitegrid")

# Caminhos dos arquivos
TRAIN_PATH = "dataset/fraud-detection/fraudTrain.csv"
TEST_PATH = "dataset/fraud-detection/fraudTest.csv"
OUTPUT_DIR = "output_images_SVM"

def setup_directories():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Diretório criado: {OUTPUT_DIR}")

def load_data(path):
    print(f"Carregando dados de {path}...")
    try:
        df = pd.read_csv(path)
        print("Dados carregados com sucesso.")
        return df
    except FileNotFoundError:
        print(f"Erro: Arquivo não encontrado em {path}")
        return None

def perform_eda(df):
    print("Realizando Análise Exploratória de Dados (EDA)...")
    
    # Distribuição de Classes
    plt.figure(figsize=(6, 4))
    sns.countplot(x='is_fraud', data=df)
    plt.title('Distribuição de Transações Fraudulentas vs Normais')
    plt.savefig(os.path.join(OUTPUT_DIR, 'class_distribution.png'))
    plt.close()
    
    fraud_pct = (df['is_fraud'].sum() / len(df)) * 100
    print(f"Porcentagem de Transações Fraudulentas: {fraud_pct:.2f}%")
    
    # Distribuição do Valor da Transação
    plt.figure(figsize=(10, 6))
    sns.histplot(df[df['is_fraud'] == 0]['amt'], bins=50, color='blue', label='Normal', kde=True, stat="density", common_norm=False)
    sns.histplot(df[df['is_fraud'] == 1]['amt'], bins=50, color='red', label='Fraude', kde=True, stat="density", common_norm=False)
    plt.title('Distribuição do Valor da Transação por Classe')
    plt.xlabel('Valor (Amount)')
    plt.legend()
    plt.xlim(0, 2000)
    plt.savefig(os.path.join(OUTPUT_DIR, 'amount_distribution.png'))
    plt.close()

def preprocess_data(df):
    print("Pré-processando dados...")
    # Converter data e hora da transação
    df['trans_date_trans_time'] = pd.to_datetime(df['trans_date_trans_time'])

    # Extrair features
    df['hour'] = df['trans_date_trans_time'].dt.hour
    df['day_of_week'] = df['trans_date_trans_time'].dt.dayofweek

    # Idade do titular da conta
    df['dob'] = pd.to_datetime(df['dob'])
    df['age'] = (df['trans_date_trans_time'] - df['dob']).dt.days // 365

    # Remover colunas de alta cardinalidade ou irrelevantes
    cols_to_drop = ['trans_num', 'cc_num', 'street', 'first', 'last', 'merchant', 'job', 'dob', 'trans_date_trans_time', 'city', 'zip', 'lat', 'long', 'merch_lat', 'merch_long', 'unix_time']
    df_clean = df.drop(columns=cols_to_drop)
    
    return df_clean

def encode_features(df):
    print("Codificando features...")
    le = LabelEncoder()
    categorical_cols = ['category', 'gender', 'state']

    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    
    return df

def plot_correlation(df):
    print("Gerando matriz de correlação...")
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Matriz de Correlação')
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_matrix.png'))
    plt.close()

def train_model(X, y):
    print("Treinando modelo SVM (LinearSVC)...")
    # Escalonar Features (Crítico para SVM)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Dividir em treino e validação (80/20)
    X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    
    # Inicializar e treinar LinearSVC
    # Usando class_weight='balanced' para lidar com o desbalanceamento severo
    svm_model = LinearSVC(random_state=42, dual=False, max_iter=1000, class_weight='balanced')
    svm_model.fit(X_train, y_train)
    print("Modelo treinado.")
    
    # Feature Importance (Coeficientes)
    print("\nTop 5 Features Importantes (Coeficientes Absolutos):")
    print(pd.Series(abs(svm_model.coef_[0]), index=X.columns).sort_values(ascending=False).head(5))
    
    return svm_model, X_val, y_val

def evaluate_model(model, X_val, y_val):
    print("Avaliando modelo...")
    y_pred = model.predict(X_val)

    # Métricas
    acc = accuracy_score(y_val, y_pred)
    print(f"Acurácia: {acc:.4f}")
    print("\nRelatório de Classificação:")
    print(classification_report(y_val, y_pred))

    # Matriz de Confusão
    plt.figure(figsize=(6, 4))
    sns.heatmap(confusion_matrix(y_val, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title('Matriz de Confusão')
    plt.xlabel('Previsto')
    plt.ylabel('Real')
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    plt.close()

def main():
    setup_directories()
    
    df = load_data(TRAIN_PATH)
    if df is not None:
        perform_eda(df)
        
        df_clean = preprocess_data(df)
        df_encoded = encode_features(df_clean)
        
        plot_correlation(df_encoded)
        
        X = df_encoded.drop('is_fraud', axis=1)
        y = df_encoded['is_fraud']
        
        model, X_val, y_val = train_model(X, y)
        evaluate_model(model, X_val, y_val)

if __name__ == "__main__":
    main()
