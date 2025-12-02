import streamlit as st
import pandas as pd
from io import BytesIO
from openai import OpenAI
import json
from elasticsearch import Elasticsearch
import numpy as np
from typing import Dict, Any, Optional, Tuple

# Initialize OpenAI client (using secrets)
@st.cache_resource
def get_openai_client():
    try:
        api_key = st.secrets["openai_api_key"]
    except (KeyError, FileNotFoundError):
        st.error("OpenAI API key not found in secrets. Please add it to secrets.toml")
        st.stop()
    return OpenAI(api_key=api_key)

# Initialize Elasticsearch (using secrets or fallback to hardcoded values)
@st.cache_resource
def get_elasticsearch_client():
    try:
        # Try to get from secrets first
        elastic_url = st.secrets["elastic"]["url"]
        index_name = st.secrets["elastic"]["index_name"]
    except (KeyError, FileNotFoundError):
        # Fallback to hardcoded values for local development
        elastic_url = "https://elastic:NuwRaaWUktq5FM1QJZe6iexV@my-deployment-3eafc9.es.ap-south-1.aws.elastic-cloud.com:9243"
        index_name = "accounting_classification"
    
    return Elasticsearch(elastic_url), index_name

def initialize_session_state():
    """Initialize all session state variables with proper defaults"""
    defaults = {
        'df': None,
        'ai_results': {},  # Changed from list to dict for consistency
        'processed_df': None,
        'unique_vendors': set(),
        'rules': [],
        'es_matched': 0,
        'rules_applied': False,
        'remaining_df': None
    }
    
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value

def is_valid_vendor(vendor: str) -> bool:
    """Check if vendor name is valid"""
    if not vendor or pd.isna(vendor):
        return False
    invalid_names = {"unclassified", "n/a", "unknown", "none", "", "error"}
    return str(vendor).lower().strip() not in invalid_names

def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate uploaded dataframe has required columns"""
    required_columns = ['Description', 'Credit', 'Debit']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        return False, f"Missing required columns: {', '.join(missing_columns)}"
    
    return True, "Valid"

def classify_credit_debit(df: pd.DataFrame) -> pd.DataFrame:
    """Classify transactions as Credit or Debit based on column values and create Amount column"""
    df = df.copy()

    if "Debit" not in df.columns or "Credit" not in df.columns:
        raise ValueError("Input DataFrame must contain 'Debit' and 'Credit' columns.")

    # Clean numeric values - handle various data issues
    def clean_numeric_column(series):
        """Clean a numeric column by removing non-numeric characters and converting to float"""
        return (
            series
            .astype(str)
            .str.replace(",", "", regex=False)  # Remove commas
            .str.replace("$", "", regex=False)  # Remove currency symbols
            .str.replace("₹", "", regex=False)  # Remove rupee symbol
            .str.strip()  # Remove whitespace
            .replace(["", "nan", "None", "NaN", "-"], np.nan)  # Replace empty/invalid values
            .apply(lambda x: np.nan if not str(x).replace(".", "").replace("-", "").isdigit() else x)  # Keep only numeric values
            .astype(float, errors='ignore')
        )
    
    df["Debit_clean"] = clean_numeric_column(df["Debit"])
    df["Credit_clean"] = clean_numeric_column(df["Credit"])

    # Create Credit/Debit column
    df["Credit/Debit"] = np.where(
        df["Debit_clean"].notna() & (df["Debit_clean"] != 0), "Debit",
        np.where(df["Credit_clean"].notna() & (df["Credit_clean"] != 0), "Credit", "None")
    )

    # Create Amount column (absolute value from either Debit or Credit)
    df["Amount"] = np.where(
        df["Debit_clean"].notna() & (df["Debit_clean"] != 0), 
        df["Debit_clean"],
        np.where(df["Credit_clean"].notna() & (df["Credit_clean"] != 0), df["Credit_clean"], 0)
    )

    df.drop(columns=["Debit_clean", "Credit_clean"], inplace=True)
    return df

def push_to_es(unique_id: str, vendor: str, category: str) -> Optional[Dict]:
    """Push to Elasticsearch with validation"""
    try:
        es, index_name = get_elasticsearch_client()
        
        if not is_valid_vendor(vendor) or not category:
            return None
        
        # Check if exact combination exists
        existing = search_in_es(vendor)
        if existing and existing == category:
            return None  # Already exists with same category
            
        payload = {
            "unique_id": unique_id,
            "Vendor/Customer": vendor,
            "Category": category
        }
        response = es.index(index=index_name, document=payload)
        return response
    except Exception as e:
        st.error(f"Elasticsearch error: {str(e)}")
        return None

def search_in_es(vendor: str) -> Optional[str]:
    """Search in Elasticsearch for existing category"""
    try:
        if not is_valid_vendor(vendor):
            return None
        
        es, index_name = get_elasticsearch_client()
        
        query = {
            "query": {
                "match": {
                    "Vendor/Customer": vendor
                }
            }
        }
        response = es.search(index=index_name, body=query)
        
        if response["hits"]["hits"]:
            return response["hits"]["hits"][0]["_source"]["Category"]
    except Exception as e:
        st.error(f"Elasticsearch search error: {str(e)}")
    return None

def create_system_prompt() -> str:
    """Create system prompt for AI classification"""
    return """You are an expert accountant responsible for accurately categorizing bank transactions and extracting vendor/customer names according to strict criteria. 
    For each transaction, provide a JSON output in the following format:
    {
        "Vendor/Customer": "<Extracted name or entity involved in the transaction>",
        "Category": "<One category from the strictly defined list>",
        "Explanation": "<Brief reasoning for the chosen category based on the description, Cr/Dr indicator, and narration if provided>"
    }
    
    For Vendor/Customer extraction:
    1. Extract the actual business or individual name from the transaction description
    2. Remove any transaction-related text, dates, or reference numbers
    3. If no clear vendor/customer name can be found, use the most relevant entity name from the description
    4. Do not use 'Unknown' or 'Not specified' - extract the best possible name
    
    For Category selection:
    1. Choose only from the provided category list
    2. Match the category based on transaction nature and Credit/Debit indicator
    3. Consider both the description and the transaction type for categorization
    4. If uncertain, choose the most appropriate category based on available information
    
    For Explanation:
    1. Provide a brief, clear reason for the category selection
    2. Reference specific parts of the description that led to the categorization
    3. Include any key indicators that helped determine the category
    
    Ensure that your response includes only the JSON output without any accompanying text."""

def get_ledger_data() -> Dict[str, Dict[str, str]]:
    """Return ledger data for credit and debit categories"""
    return {
        "Credit": {
            "Sale of Goods/Services": "Revenue from sale of goods or services",
            "Interest Income": "If any interest income is received",
            "Cost of Services / Cost of Sales": "Expenses incurred for services or sales",
            "Salaries and Wages": "Salary payment to employees",
            "Bank Charges": "Bank charges debited from the bank statement",
            "Capital Infusion": "Capital contribution made by the director",
            "Loan from Bank": "Loan proceeds received from the bank",
            # Add all other credit categories...
        },
        "Debit": {
            "Salaries and wages": "Salary payment to employees",
            "Bank charges": "Bank charges debited from bank statement",
            "Interest on borrowings": "Interest payment on loans borrowed",
            "Professional charges": "Fee paid to professionals",
            # Add all other debit categories...
        }
    }

def create_user_prompt(description: str, cr_dr_indicator: str, narration: Optional[str] = None) -> str:
    """Create user prompt for AI classification"""
    ledger_data = get_ledger_data()
    
    if cr_dr_indicator not in ledger_data:
        return "Invalid value for Credit/Debit indicator. Must be 'Credit' or 'Debit'."

    categories = ledger_data[cr_dr_indicator]

    prompt = f"""
    ### Task: Categorize Bank Transactions into Predefined Accounting Categories.

    #### **Transaction Details**:
    - **Description**: {description}
    - **Credit/Debit**: {cr_dr_indicator}
    """
    
    if narration:
        prompt += f"- **Narration**: {narration}\n"

    prompt += "\n#### **Instructions**:\n1. Choose one category for the transaction from the following:\n"

    for category, definition in categories.items():
        prompt += f"       - {category}: {definition}\n"

    prompt += """
    2. Justify the category assignment with a brief explanation.
    3. Extract vendor/customer names only if applicable.
    4. If details are unclear, make an educated guess or mark as "Unclassified."
    """

    return prompt

def get_categories_for_type(transaction_type: str) -> list:
    """Get categories based on transaction type from ledger data"""
    ledger_data = get_ledger_data()
    return sorted(ledger_data.get(transaction_type, {}).keys())

def process_with_ai(row: pd.Series) -> Dict[str, Any]:
    """Process a single transaction with AI"""
    try:
        client = get_openai_client()
        system_prompt = create_system_prompt()
        user_prompt = create_user_prompt(
            description=row['Description'],
            cr_dr_indicator=row['Credit/Debit'],
            narration=row.get('Narration') if 'Narration' in row else None
        )
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
            max_tokens=2000
        )
        
        content = response.choices[0].message.content.strip()
        
        # Clean JSON string
        content = content.replace('\n', ' ').strip()
        if not content.startswith('{'):
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            if start_idx != -1 and end_idx != 0:
                content = content[start_idx:end_idx]
        
        return json.loads(content)
        
    except json.JSONDecodeError as e:
        st.error(f"JSON parsing error: {str(e)}")
        return {"Vendor/Customer": "", "Category": "", "Explanation": "Error parsing AI response"}
    except Exception as e:
        st.error(f"AI Processing error: {str(e)}")
        return {"Vendor/Customer": "", "Category": "", "Explanation": str(e)}

def apply_rules(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Apply classification rules to dataframe"""
    df = df.copy()
    
    if "Category" not in df.columns:
        df["Category"] = ""
    
    if "Extracted_Vendor" not in df.columns:
        df["Extracted_Vendor"] = ""

    if "Amount" in df.columns:
        df["Amount"] = pd.to_numeric(
            df["Amount"].astype(str).str.replace(",", ""),
            errors='coerce'
        )
    
    classified_mask = pd.Series(False, index=df.index)
    
    for rule in st.session_state.rules:
        mask = pd.Series(True, index=df.index)
        
        # Vendor condition
        if rule["vendor_condition"] == "equals":
            mask &= df["Extracted_Vendor"].str.lower() == rule["vendor_value"].lower()
        else:
            mask &= df["Extracted_Vendor"].str.contains(rule["vendor_value"], case=False, na=False)
        
        # Amount condition (fixed: was using amount_operator, now using amount_condition)
        amount_value = float(rule["amount_value"])
        if rule["amount_condition"] == "greater than":
            mask &= df["Amount"] > amount_value
        elif rule["amount_condition"] == "less than":
            mask &= df["Amount"] < amount_value
        elif rule["amount_condition"] == "equals":
            mask &= df["Amount"] == amount_value
        
        # Transaction Type
        mask &= df["Credit/Debit"] == rule["transaction_type"]
        
        df.loc[mask, "Category"] = rule["category"]
        classified_mask |= mask
    
    return df, classified_mask

def main():
    st.set_page_config(page_title="Bank Statement Classifier", layout="wide")
    st.title("Bank Statement Classifier")
    
    # Initialize session state
    initialize_session_state()
    
    # File upload
    uploaded_file = st.file_uploader("Upload Excel/CSV", type=["xlsx", "csv"])
    
    if uploaded_file:
        # Initial file processing
        if st.session_state.df is None:
            try:
                # Read file
                df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
                
                # Display sample of uploaded data for debugging
                with st.expander("📊 View Uploaded Data Sample", expanded=False):
                    st.write(f"**Total Rows:** {len(df)}")
                    st.write(f"**Columns:** {', '.join(df.columns.tolist())}")
                    st.dataframe(df.head(10))
                
                # Validate dataframe
                is_valid, message = validate_dataframe(df)
                if not is_valid:
                    st.error(message)
                    return
                
                # Classify Credit/Debit if not present
                if 'Credit/Debit' not in df.columns:
                    df = classify_credit_debit(df)
                
                # Create Amount column if not present
                if 'Amount' not in df.columns:
                    df = classify_credit_debit(df)  # This also creates Amount column
                
                # Initialize required columns
                df['Extracted_Vendor'] = ''
                df['Category'] = ''
                df['AI_Category'] = ''
                
                st.session_state.df = df.copy()
                
                # Process transactions
                st.write("Processing transactions...")
                progress = st.progress(0)
                total_transactions = len(df)
                es_matched = 0
                ai_results = {}
                
                for idx, row in df.iterrows():
                    # Check Elasticsearch first
                    existing_category = search_in_es(row['Description'])
                    if existing_category:
                        es_matched += 1
                        df.loc[idx, 'Category'] = existing_category
                    else:
                        # Process with AI
                        result = process_with_ai(row)
                        ai_results[idx] = result
                        df.loc[idx, 'Extracted_Vendor'] = result.get("Vendor/Customer", "")
                        df.loc[idx, 'AI_Category'] = result.get("Category", "")
                        if is_valid_vendor(result.get("Vendor/Customer")):
                            st.session_state.unique_vendors.add(result["Vendor/Customer"])
                    
                    progress.progress((idx + 1) / total_transactions)
                
                st.session_state.es_matched = es_matched
                st.session_state.ai_results = ai_results
                st.session_state.df = df
                
                # Create remaining_df
                remaining_mask = df['Category'] == ''
                st.session_state.remaining_df = df[remaining_mask].copy()
                
                st.success(f"✅ {es_matched} out of {total_transactions} transactions found in database")
                
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
                return
        
        # Display remaining transactions
        if st.session_state.remaining_df is not None and len(st.session_state.remaining_df) > 0:
            st.subheader(f"📋 Remaining Transactions ({len(st.session_state.remaining_df)})")
            st.dataframe(
                st.session_state.remaining_df[['Description', 'Extracted_Vendor', 'Amount', 'AI_Category']],
                use_container_width=True
            )
            
            # Classification method selection
            method = st.radio(
                "Choose classification method:",
                ["Use AI Classifications", "Write Rules"],
                horizontal=True
            )
            
            if method == "Write Rules":
                with st.expander("🔧 Create Classification Rules", expanded=True):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        vendor_condition = st.selectbox(
                            "Vendor Name Condition",
                            ["equals", "contains"],
                            key="vendor_condition"
                        )
                        vendor_value = st.selectbox(
                            "Select Vendor",
                            sorted(list(st.session_state.unique_vendors)),
                            key="vendor_value"
                        )
                    
                    with col2:
                        amount_condition = st.selectbox(
                            "Amount Condition",
                            ["greater than", "less than", "equals"],
                            key="amount_condition"
                        )
                        amount_value = st.number_input(
                            "Amount Value",
                            min_value=0.0,
                            step=0.01,
                            format="%.2f",
                            key="amount_value"
                        )
                    
                    transaction_type = st.selectbox(
                        "Transaction Type",
                        ["Credit", "Debit"],
                        key="transaction_type"
                    )
                    
                    categories = get_categories_for_type(transaction_type)
                    category = st.selectbox("Select Category", categories, key="category")
                    
                    if st.button("➕ Add Rule", type="primary"):
                        new_rule = {
                            "vendor_condition": vendor_condition,
                            "vendor_value": vendor_value,
                            "amount_condition": amount_condition,
                            "amount_value": amount_value,
                            "transaction_type": transaction_type,
                            "category": category
                        }
                        st.session_state.rules.append(new_rule)
                        st.success("✅ Rule added successfully!")
                        st.rerun()
                
                # Display current rules
                if st.session_state.rules:
                    st.subheader("📜 Current Rules")
                    for i, rule in enumerate(st.session_state.rules):
                        col1, col2 = st.columns([4, 1])
                        with col1:
                            st.write(f"**Rule {i+1}:** {rule['vendor_value']} ({rule['vendor_condition']}) | "
                                   f"Amount {rule['amount_condition']} {rule['amount_value']} | "
                                   f"{rule['transaction_type']} → {rule['category']}")
                        with col2:
                            if st.button("🗑️", key=f"delete_rule_{i}"):
                                st.session_state.rules.pop(i)
                                st.rerun()
                    
                    if st.button("✨ Apply Rules", type="primary"):
                        with st.spinner("Applying rules..."):
                            classified_df, matched_mask = apply_rules(st.session_state.remaining_df)
                            
                            if matched_mask.any():
                                matched_transactions = classified_df[matched_mask]
                                remaining_transactions = classified_df[~matched_mask]
                                
                                st.success(f"✅ {len(matched_transactions)} transactions classified by rules")
                                
                                st.subheader("✔️ Matched Transactions")
                                st.dataframe(
                                    matched_transactions[['Description', 'Extracted_Vendor', 'Amount', 'Category']],
                                    use_container_width=True
                                )
                                
                                if len(remaining_transactions) > 0:
                                    st.subheader(f"📋 Remaining Transactions ({len(remaining_transactions)})")
                                    st.dataframe(
                                        remaining_transactions[['Description', 'Extracted_Vendor', 'Amount', 'AI_Category']],
                                        use_container_width=True
                                    )
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    if st.button("✅ Approve Rule Classifications", type="primary"):
                                        success_count = 0
                                        for _, row in matched_transactions.iterrows():
                                            result = push_to_es(
                                                row["Description"],
                                                row["Extracted_Vendor"],
                                                row["Category"]
                                            )
                                            if result:
                                                success_count += 1
                                        st.success(f"💾 {success_count} classifications saved to database!")
                                        st.session_state.remaining_df = remaining_transactions
                                        st.rerun()
                                
                                with col2:
                                    if len(remaining_transactions) > 0:
                                        if st.button("🤖 Process Remaining with AI"):
                                            remaining_transactions['Category'] = remaining_transactions['AI_Category']
                                            st.session_state.remaining_df = remaining_transactions
                                            st.rerun()
                            else:
                                st.warning("⚠️ No transactions matched the current rules")
            
            else:  # Use AI Classifications
                st.subheader("🤖 AI Classifications")
                st.session_state.remaining_df['Category'] = st.session_state.remaining_df['AI_Category']
                
                st.dataframe(
                    st.session_state.remaining_df[['Description', 'Extracted_Vendor', 'Amount', 'Category']],
                    use_container_width=True
                )
                
                if st.button("✅ Approve AI Classifications", type="primary"):
                    success_count = 0
                    for _, row in st.session_state.remaining_df.iterrows():
                        result = push_to_es(
                            row["Description"],
                            row["Extracted_Vendor"],
                            row["Category"]
                        )
                        if result:
                            success_count += 1
                    st.success(f"💾 {success_count} AI classifications saved to database!")
                    st.session_state.remaining_df = pd.DataFrame()
                    st.rerun()
        
        else:
            st.success("🎉 All transactions have been classified!")
        
        # Download button
        if st.session_state.df is not None:
            output = BytesIO()
            st.session_state.df.to_excel(output, index=False, engine='openpyxl')
            output.seek(0)
            
            st.download_button(
                label="📥 Download Processed File",
                data=output,
                file_name="classified_transactions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="download_button"
            )

if __name__ == "__main__":
    main()