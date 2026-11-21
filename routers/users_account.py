from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status   
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from db.database import get_async_db, get_db
from models.users import User, UserUpdate
from models.users import User, UserCreate

router = APIRouter(prefix="/users_account")

# Create user ============================================= 
@router.post(
    "", 
    response_model=UserCreate,
    status_code=status.HTTP_201_CREATED,
    )
asy nc def create_new_username(user: UserCreate, db: AsyncSession = Depends(get_async_db)):
    # Check if username exists (async) --------------------------------
    result = await db.execute(
        select(User).where(User.username == user.username),
    )
    existing_user = result.scalar_one_or_none()
    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="USER_ALREADY_EXISTS",
        )
    new_user = User(username=user.username, password=user.newPassword)
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)
    return new_user 

async def create_new_username(user: UserCreate, db: AsyncSession = Depends(get_db)):

    # Check if username exists (async) --------------------------------
    result = await db.execute(
        select(User).where(User.username == user.username),
    )
    existing_user = result.scalar_one_or_none()
    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="USER_ALREADY_EXISTS",
        )

    #  No exception — create and return new user ----------------------
    new_user = User(username=user.username, password=user.newPassword)
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)
    return new_user

# Delete User ============================================= 
@router.delete("/{username}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(username: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(User).where(User.username == username),
    )
    existing_user = result.scalar_one_or_none()
    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="USER_ALREADY_EXISTS",
        )
    new_username = User(username=user.username, password=user.newPassword)
    db.add(new_username)
    await db.commit()
    await db.refresh(new_username)
    return new_username

# ── Update user ─────────────────────────────────────────────────────────
@router.patch("/userupdate", response_model=UserUpdate)
def update_username(user: UserUpdate, db: Session = Depends(get_db)):
    try:
        old_username = User(username=user.username, password=user.oldPassword)
        if old_username != user.username:
            raise HTTPException(status_code=400, detail="Invalid username") 
        new_username = User(username=user.username, password=user.newPassword)
        db.add(new_username)
        db.commit()
        db.refresh(new_username)
        return new_username
    except OperationalError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {e.orig}",
        )   