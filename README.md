# College Enquiry Chatbot

A chatbot that answers college enquiries using information from a text file. It finds matching paragraphs with TF-IDF and uses a local AI model (llama3.2 via Ollama) to write the answer. Fee questions are redirected to the college office.

## Run

1. Install Python and [Ollama](https://ollama.com).
2. Run:

```
ollama pull llama3.2
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py`: chatbot code
- `college_info.txt`: college details (currently sample data)
- `requirements.txt`: Python packages

## Limitations

Keyword matching works best with English questions that use the same words as the data file.