import requests


class LocalLLM:

    def __init__(
        self,
        model="phi3:mini",
        base_url="http://localhost:11434"
    ):

        self.model = model
        self.base_url = base_url


    def generate(
        self,
        prompt,
        temperature=0.2
    ):

        url = f"{self.base_url}/api/generate"

        payload = {

            "model": self.model,

            "prompt": prompt,

            "stream": False,

            "options": {

                "temperature": temperature

            }

        }

        try:

            response = requests.post(
                url,
                json=payload,
                timeout=180
            )

            response.raise_for_status()

            result = response.json()

            return result["response"]

        except requests.exceptions.ConnectionError:

            return (
                "Error: Cannot connect to Ollama. "
                "Make sure Ollama is running."
            )

        except Exception as e:

            return f"Error: {str(e)}"