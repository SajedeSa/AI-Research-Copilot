import requests



class LocalLLM:
    """
    Local LLM interface using Ollama.

    Optimized for:
    - Academic QA
    - RAG pipelines
    - Strict factual extraction
    - Low hallucination generation
    """



    def __init__(
        self,
        model="phi3:mini",
        base_url="http://localhost:11434"
    ):

        self.model = model
        self.base_url = base_url.rstrip("/")




    def generate(
        self,
        prompt,
        temperature=0.0
    ):
        """
        Generate response from local Ollama model.
        """



        url = (
            f"{self.base_url}/api/generate"
        )



        payload = {

            "model": self.model,

            "prompt": prompt,

            "stream": False,


            "options": {

                # Prevent creative answers
                "temperature": temperature,


                # Reduce randomness
                "top_k": 10,

                "top_p": 0.5,


                # Avoid repeating phrases
                "repeat_penalty": 1.15,


                # Limit long unnecessary answers
                "num_predict": 512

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



            if not isinstance(result, dict):

                return (
                    "Error: Invalid response "
                    "format from Ollama."
                )



            answer = result.get(
                "response",
                ""
            )



            if not answer:

                return (
                    "Error: Empty response "
                    "received from Ollama."
                )



            return answer.strip()




        except requests.exceptions.ConnectionError:


            return (
                "Error: Cannot connect to Ollama. "
                "Make sure Ollama is running."
            )




        except requests.exceptions.Timeout:


            return (
                "Error: Ollama request timed out."
            )




        except requests.exceptions.HTTPError as e:


            return (
                f"Error: Ollama HTTP error: {str(e)}"
            )




        except Exception as e:


            return (
                f"Error: {str(e)}"
            )