class Bank:

    def __init__(self):  # Constructor default
        self.__code = ""
        self.__address = ""

    def __init__(self, p_code, p_address):  # Constructor overload
        self.__code = p_code
        self.__address = p_address

    # GETS
    @property
    def code(self):
        return self.__code

    @code.setter
    def code(self, p_code):
        self.__code = p_code

    @property
    def address(self):
        return self.__address

    @address.setter
    def address(self, p_address):
        self.__address = p_address

    def manages(self):
        print("...")

    def maintains(self):
        print("...")


class Customer:

    def __init__(self):  # Constructor default
        self.__name = ""
        self.__address = ""
        self.__dob = ""
        self.__card_number = ""
        self.__pin = ""

    def __init__(self, p_name, p_address, p_dob, p_card_number, p_pin):  # Constructor overload
        self.__name = p_name
        self.__address = p_address
        self.__dob = p_dob
        self.__card_number = p_card_number
        self.__pin = p_pin

    # GETS
    @property
    def name(self):
        return self.__name

    @name.setter
    def name(self, p_name):
        self.__name = p_name

    @property
    def address(self):
        return self.__address

    @address.setter
    def address(self, p_address):
        self.__address = p_address

    @property
    def dob(self):
        return self.__dob

    @dob.setter
    def dob(self, p_dob):
        self.__dob = p_dob

    @property
    def card_number(self):
        return self.__card_number

    @card_number.setter
    def card_number(self, p_card_number):
        self.__card_number = p_card_number

    @property
    def pin(self):
        return self.__pin

    @pin.setter
    def pin(self, p_pin):
        self.__pin = p_pin

    def verify_password(self):
        print("...")

    def __str__(self):
        return f'Customer: name: {self.__name}, adress: {self.__adress}, dob: {self.__dob}, card_number: {self.__card_number}, pin: {self.__pin}'
        pass

class ATM:

    def __init__(self):  # Constructor default
        self.__location = ""
        self.__managedby = ""

    def __init__(self, p_location, p_managedby):  # Constructor overload
        self.__location = p_location
        self.__managedby = p_managedby

    # GETS
    @property
    def location(self):
        return self.__location

    @location.setter
    def location(self, p_location):
        self.__location = p_location

    @property
    def managedby(self):
        return self.__managedby

    @managedby.setter
    def managedby(self, p_managedby):
        self.__managedby = p_managedby

    def identifies(self):
        print("...")

    def transactions(self):
        print("...")


from abc import ABCMeta, abstractmethod


class Account(metaclass=ABCMeta):

    def __init__(self, p_account_no="", p_balance=0):
        self.__account_no = p_account_no
        self.__balance = p_balance

    @property
    def account_no(self):
        return self.__account_no

    @account_no.setter
    def account_no(self, p_account_no):
        self.__account_no = p_account_no

    @property
    def balance(self):
        return self.__balance

    @balance.setter
    def balance(self, p_balance):
        self.__balance = p_balance

    @abstractmethod
    def deposit(self):
        pass

    @abstractmethod
    def withdraw(self):
        pass

    def createTransaction(self):
        print("...")


class CurrentAccount(Account):

    def __init__(self, p_account_no="", p_balance=0):
        super().__init__(p_account_no, p_balance)

    def deposit(self):
        print("...")

    def withdraw(self):
        print("...")


class SavingAccount(Account):

    def __init__(self, p_account_no="", p_balance=0):
        super().__init__(p_account_no, p_balance)

    def deposit(self):
        print("...")

    def withdraw(self):
        print("...")

class ATMTransactions:

    def __init__(self):  # Constructor default
        self.__transaction_id = ""
        self.__date = ""
        self.__type = ""
        self.__amount = 0
        self.__post_balance = 0

    def __init__(self, p_transaction_id, p_date, p_type, p_amount, p_post_balance):  # Constructor overload
        self.__transaction_id = p_transaction_id
        self.__date = p_date
        self.__type = p_type
        self.__amount = p_amount
        self.__post_balance = p_post_balance

    # GETS
    @property
    def transaction_id(self):
        return self.__transaction_id

    @transaction_id.setter
    def transaction_id(self, p_transaction_id):
        self.__transaction_id = p_transaction_id

    @property
    def date(self):
        return self.__date

    @date.setter
    def date(self, p_date):
        self.__date = p_date

    @property
    def type(self):
        return self.__type

    @type.setter
    def type(self, p_type):
        self.__type = p_type

    @property
    def amount(self):
        return self.__amount

    @amount.setter
    def amount(self, p_amount):
        self.__amount = p_amount

    @property
    def post_balance(self):
        return self.__post_balance

    @post_balance.setter
    def post_balance(self, p_post_balance):
        self.__post_balance = p_post_balance

    def modifies(self):
        print("...")