# LangChain Google Generative AI Application

This project is a web application built with FastAPI and the LangChain framework. It uses Google's Generative AI models to provide responses via a web API.

## 🚀 Setup and Installation

### Prerequisites

* Python 3.9 or newer.

* An Anaconda environment is recommended for dependency management.

### Installation

1.  **Clone the repository (if applicable)**

    ```bash
    git clone <your-repo-url>
    cd <your-project-directory>
    ```

2.  **Create and activate a new virtual environment**
    It's best practice to use a dedicated environment for your project.

    ```bash
    conda create -n langchain_env python=3.10
    conda activate langchain_env
    ```

3.  **Install the dependencies**
    Install all the required Python packages using `pip` and the `requirements.txt` file.

    ```bash
    pip install -r requirements.txt
    ```

    > **Note:** If you are unsure about the exact versions you need, you can generate a complete list of your installed packages by running `pip freeze > requirements.txt` in your activated environment.

## 🏃 Running the Application

To start the API server, simply run the following command from your terminal:

```bash
uvicorn final_submission:app --reload   
```

##  Test it on a URL with any UCID prefix. For example:
```bash
http://127.0.0.1:8000/summarize?ucid=US-3949376-A-CLM-00001
```