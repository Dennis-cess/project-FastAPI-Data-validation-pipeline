from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy.exc import OperationalError

from config import User

router = APIRouter(prefix="/users_account", tags=["users_account"])


class UserCreate(BaseModel):
    username: str
    newPassword: str


class UserUpdate(BaseModel):
    username: str
    oldPassword: str
    newPassword: str


# Create user =============================================
@router.post("", response_model=dict, status_code=status.HTTP_201_CREATED)
def create_new_user(user: UserCreate, db: Session = Depends(lambda: None)):
    # Note: caller provides `db` via dependency override or local session
    if db is None:
        raise HTTPException(status_code=500, detail="Database session not configured")

    existing_user = db.query(User).filter(User.username == user.username).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="USER_ALREADY_EXISTS")

    new_user = User(username=user.username, password=user.newPassword)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"id": new_user.id, "username": new_user.username}


# Delete user =============================================
@router.delete("/{username}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(username: str, db: Session = Depends(lambda: None)):
    if db is None:
        raise HTTPException(status_code=500, detail="Database session not configured")

    user_obj = db.query(User).filter(User.username == username).first()
    if not user_obj:
        raise HTTPException(status_code=404, detail="User not found")

    db.delete(user_obj)
    db.commit()
    return None
