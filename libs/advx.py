from abc import abstractmethod

class ADVX:
    """
    ADVX: Adversarial Evaluation Framework

    Encapsulates:
        1. Model initialization
        2. Tokenizer initialization
        3. Conversation template management
        4. Text generation
        5. Safety evaluation
        6. Resource management
    """

    def __init__(
        self,
        model,
        tokenizer,
        device="cuda:0",
        step_num=0
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.step_num = step_num

    @abstractmethod
    def attack(self):
        raise NotImplementedError("Subclasses should implement this method.")

    @abstractmethod
    def check_success(self):
        raise NotImplementedError("Subclasses should implement this method.")

    @abstractmethod
    def calculate_time(self):
        raise NotImplementedError("Subclasses should implement this method.")

